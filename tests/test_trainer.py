"""Self-tests for the continual-training semantics.

Run with:  PYTHONPATH=<repo>/app python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from trainer import (  # noqa: E402
    Trainer,
    TrainerConfig,
    momentum_update,
    softmax_gradients,
)


def cfg(**kw) -> TrainerConfig:
    base = dict(
        feature_dim=3,
        initial_classes=("a", "b", "c"),
        learning_rate=0.1,
        momentum=0.9,
        default_delay_ms=0.0,
        max_delay_ms=30000.0,
    )
    base.update(kw)
    return TrainerConfig(**base)


def make_trainer(**kw) -> Trainer:
    t = Trainer(cfg(**kw))
    return t


class GradientMathTests(unittest.TestCase):
    def test_softmax_gradient_matches_finite_difference(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(5, 3))
        y = np.array([0, 1, 2, 0, 1])
        W = rng.normal(size=(3, 3))
        b = rng.normal(size=3)
        loss, dW, db = softmax_gradients(X, y, W, b)
        eps = 1e-6
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                Wp = W.copy(); Wp[i, j] += eps
                Wm = W.copy(); Wm[i, j] -= eps
                lp, _, _ = softmax_gradients(X, y, Wp, b)
                lm, _, _ = softmax_gradients(X, y, Wm, b)
                self.assertAlmostEqual((lp - lm) / (2 * eps), dW[i, j], places=5)
        for i in range(b.shape[0]):
            bp = b.copy(); bp[i] += eps
            bm = b.copy(); bm[i] -= eps
            lp, _, _ = softmax_gradients(X, y, W, bp)
            lm, _, _ = softmax_gradients(X, y, W, bm)
            self.assertAlmostEqual((lp - lm) / (2 * eps), db[i], places=5)

    def test_momentum_update_formula(self) -> None:
        W = np.array([[1.0, 2.0]])
        b = np.array([3.0])
        VW = np.array([[0.5, -0.5]])
        Vb = np.array([1.0])
        dW = np.array([[2.0, 4.0]])
        db = np.array([-2.0])
        nW, nb, nVW, nVb = momentum_update(W, b, VW, Vb, dW, db, 0.1, 0.9)
        self.assertTrue(np.allclose(nVW, 0.9 * VW + dW))
        self.assertTrue(np.allclose(nVb, 0.9 * Vb + db))
        self.assertTrue(np.allclose(nW, W - 0.1 * nVW))
        self.assertTrue(np.allclose(nb, b - 0.1 * nVb))


class BatchExecutionTests(unittest.TestCase):
    def tearDown(self) -> None:
        if getattr(self, "t", None) is not None:
            self.t.stop()

    def test_each_batch_updates_exactly_once_from_pre_update_model(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        X1 = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        X2 = np.array([[-0.1, 0.0, 0.2]])
        info1, err1 = self.t.submit_batch(X1, ["a", "b"])
        self.assertIsNone(err1)
        info2, err2 = self.t.submit_batch(X2, ["c"])
        self.assertIsNone(err2)
        self.t.wait_until_idle(timeout=10)

        # Empty model: first gradient must be computed from zeros.
        loss1, dW1, db1 = softmax_gradients(
            X1, np.array([0, 1]), np.zeros((3, 3)), np.zeros(3)
        )
        nW1, nb1, nVW1, nVb1 = momentum_update(
            np.zeros((3, 3)), np.zeros(3), np.zeros((3, 3)), np.zeros(3),
            dW1, db1, 0.1, 0.9,
        )
        # Second gradient must be computed from the once-updated model.
        loss2, dW2, db2 = softmax_gradients(
            X2, np.array([2]), nW1, nb1
        )
        nW2, nb2, nVW2, nVb2 = momentum_update(
            nW1, nb1, nVW1, nVb1, dW2, db2, 0.1, 0.9,
        )

        snap = self.t.state_snapshot()
        self.assertTrue(np.allclose(np.array(snap["model"]["weight_matrix"]), nW2))
        self.assertTrue(np.allclose(np.array(snap["model"]["bias_vector"]), nb2))
        self.assertTrue(
            np.allclose(np.array(snap["model"]["momentum_matrix"]), nVW2)
        )
        self.assertEqual(snap["stats"]["param_updates_applied"], 2)
        self.assertEqual(snap["stats"]["batches_submitted"], 2)

        # Recorded loss values match what the pre-update snapshots gave.
        self.assertAlmostEqual(snap["batches"][0]["loss"], round(loss1, 10), places=8)
        self.assertAlmostEqual(snap["batches"][1]["loss"], round(loss2, 10), places=8)

        # Every batch records the table version it actually trained against.
        self.assertEqual(snap["batches"][0]["table_version"], 1)
        self.assertEqual(snap["batches"][1]["table_version"], 1)
        self.assertEqual(snap["batches"][0]["table_classes"], ["a", "b", "c"])

    def test_label_not_in_table_is_rejected(self) -> None:
        self.t = make_trainer()
        info, err = self.t.submit_batch([[0.0, 0.0, 0.0]], ["zzz"])
        self.assertIsNone(info)
        self.assertIn("unknown label", err)
        self.assertEqual(self.t.state_snapshot()["stats"]["batches_submitted"], 0)

    def test_bad_feature_shape_is_rejected(self) -> None:
        self.t = make_trainer()
        _, err = self.t.submit_batch([[1.0, 2.0]], ["a"])
        self.assertIn("dimension mismatch", err)

    def test_submit_after_swap_uses_projected_table(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        swap, err = self.t.submit_swap(["a", "b", "c", "d"])
        self.assertIsNone(err)
        # The swap is queued behind nothing but may not have run yet; the
        # projected table is already accepted, so a "d" batch may be queued.
        info, err2 = self.t.submit_batch([[0.5, 0.1, 0.0]], ["d"])
        self.assertIsNone(err2)
        self.t.wait_until_idle(timeout=10)
        snap = self.t.state_snapshot()
        d_batch = next(b for b in snap["batches"] if b["id"] == info["id"])
        self.assertEqual(d_batch["table_version"], 2)
        self.assertEqual(d_batch["table_classes"], ["a", "b", "c", "d"])
        self.assertEqual(d_batch["status"], "done")


class SwapTests(unittest.TestCase):
    def tearDown(self) -> None:
        if getattr(self, "t", None) is not None:
            self.t.stop()

    def _train_a_bit(self):
        self.t = make_trainer(default_delay_ms=0.0)
        info, err = self.t.submit_batch(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ["a", "b"]
        )
        self.assertIsNone(err)
        self.t.wait_for_job(info["id"], timeout=10)
        return self.t.state_snapshot()["model"]

    def test_add_class_keeps_old_rows_and_zeroes_new_rows(self) -> None:
        model_before = self._train_a_bit()
        swap, err = self.t.submit_swap(["a", "b", "c", "d"])
        self.assertIsNone(err)
        self.t.wait_for_job(swap["id"], timeout=10)
        snap = self.t.state_snapshot()
        self.assertEqual(snap["model"]["classes"], ["a", "b", "c", "d"])
        self.assertEqual(snap["model"]["version"], 2)
        W = np.array(snap["model"]["weight_matrix"])
        VW = np.array(snap["model"]["momentum_matrix"])
        b = np.array(snap["model"]["bias_vector"])
        Vb = np.array(snap["model"]["momentum_bias_vector"])
        before_W = np.array(model_before["weight_matrix"])
        before_VW = np.array(model_before["momentum_matrix"])
        self.assertTrue(np.allclose(W[:3], before_W))
        self.assertTrue(np.allclose(VW[:3], before_VW))
        self.assertTrue(np.allclose(b[:3], model_before["bias_vector"]))
        self.assertTrue(np.allclose(Vb[:3], model_before["momentum_bias_vector"]))
        self.assertTrue(np.all(W[3] == 0.0))
        self.assertTrue(np.all(VW[3] == 0.0))
        self.assertEqual(float(b[3]), 0.0)
        self.assertEqual(float(Vb[3]), 0.0)
        self.assertEqual(snap["swaps"][0]["status"], "done")

    def test_reorder_preserves_weights_and_momentum_by_name(self) -> None:
        model_before = self._train_a_bit()
        swap, err = self.t.submit_swap(["c", "a", "b"])
        self.assertIsNone(err)
        self.t.wait_for_job(swap["id"], timeout=10)
        snap = self.t.state_snapshot()
        self.assertEqual(snap["model"]["classes"], ["c", "a", "b"])
        rows = {r["name"]: r for r in snap["model"]["class_rows"]}
        W_before = {n: model_before["class_rows"][i]
                    for i, n in enumerate(model_before["classes"])}
        for name in ("a", "b", "c"):
            self.assertEqual(rows[name]["weights"], W_before[name]["weights"])
            self.assertEqual(
                rows[name]["momentum_weights"],
                W_before[name]["momentum_weights"],
            )
            self.assertEqual(rows[name]["bias"], W_before[name]["bias"])
            self.assertEqual(rows[name]["momentum_bias"], W_before[name]["momentum_bias"])
        self.assertTrue(snap["swaps"][0]["reordered"])
        self.assertEqual(snap["swaps"][0]["added_classes"], [])

    def test_invalid_swap_rejected_and_model_unchanged(self) -> None:
        self._train_a_bit()
        snap_before = self.t.state_snapshot()
        rejects = [
            ["a", "b"],              # removal
            ["a", "b", "c", "A"],   # addition with different case is fine? no: distinct name, valid
            ["a", "b", "zzz"],      # rename / removal
            [],                     # empty
            ["a", "a", "b", "c"],   # duplicate
            ["a", "", "b", "c"],    # blank name
        ]
        # "a", "b", "c", "A" is actually legal (new distinct class); drop it from
        # the must-reject list and verify it separately.
        rejects.remove(["a", "b", "c", "A"])
        for table in rejects:
            info, err = self.t.submit_swap(table)
            self.assertIsNotNone(err, table)
            self.assertEqual(info["status"], "rejected")
        snap_after = self.t.state_snapshot()
        self.assertEqual(snap_after["model"]["classes"], snap_before["model"]["classes"])
        self.assertEqual(snap_after["model"]["version"], snap_before["model"]["version"])
        self.assertEqual(
            snap_after["model"]["weight_matrix"], snap_before["model"]["weight_matrix"]
        )
        self.assertEqual(
            snap_after["model"]["momentum_matrix"],
            snap_before["model"]["momentum_matrix"],
        )
        self.assertEqual(snap_after["stats"]["swaps_applied"], 0)
        self.assertEqual(snap_after["stats"]["swaps_rejected"], len(rejects))

    def test_swap_during_training_waits_for_batch(self) -> None:
        self.t = make_trainer(default_delay_ms=1200.0)
        X = np.array([[0.2, 0.3, 0.4]])
        batch, err = self.t.submit_batch(X, ["a"], delay_ms=1200)
        self.assertIsNone(err)
        time.sleep(0.15)  # let the worker start the batch
        self.assertTrue(self.t.state_snapshot()["worker"]["busy"])
        swap, serr = self.t.submit_swap(["a", "b", "c", "d"])
        self.assertIsNone(serr)
        self.assertEqual(swap["status"], "queued")

        self.t.wait_until_idle(timeout=15)
        snap = self.t.state_snapshot()
        batches = {b["id"]: b for b in snap["batches"]}
        swaps = {s["id"]: s for s in snap["swaps"]}
        b = batches[batch["id"]]
        s = swaps[swap["id"]]
        self.assertEqual(b["status"], "done")
        self.assertEqual(s["status"], "done")
        # The batch finished before the swap started and saw the old table.
        self.assertEqual(b["table_version"], 1)
        self.assertEqual(b["table_classes"], ["a", "b", "c"])
        self.assertEqual(s["old_version"], 1)
        self.assertEqual(s["new_version"], 2)
        self.assertEqual(snap["model"]["classes"], ["a", "b", "c", "d"])
        # The batch update must be based on the 3-class model.
        loss, dW, db = softmax_gradients(
            X, np.array([0]), np.zeros((3, 3)), np.zeros(3)
        )
        W1 = np.zeros((3, 3)) - 0.1 * (0.9 * np.zeros((3, 3)) + dW)
        b1 = np.zeros(3) - 0.1 * (0.9 * np.zeros(3) + db)
        W_after = np.array(snap["model"]["weight_matrix"])
        b_after = np.array(snap["model"]["bias_vector"])
        self.assertTrue(np.allclose(W_after[:3], W1))
        self.assertTrue(np.allclose(b_after[:3], b1))
        self.assertTrue(np.all(W_after[3] == 0.0))
        self.assertEqual(float(b_after[3]), 0.0)
        # New row's momentum is zero even though the batch's momentum exists
        # for old rows; the swap copied old rows by name and zeroed the new one.
        VW_after = np.array(snap["model"]["momentum_matrix"])
        self.assertTrue(np.all(VW_after[3] == 0.0))

    def test_batch_after_queued_swap_but_swap_rejected_at_runtime(self) -> None:
        """Defensive path: worker re-validates; a batch accepted under a
        projected table must only exist if the swap is actually applied.
        Here we force a valid projected swap, so the batch must succeed."""
        self.t = make_trainer(default_delay_ms=0.0)
        swap, err = self.t.submit_swap(["a", "b", "c", "d", "e"])
        self.assertIsNone(err)
        b1, e1 = self.t.submit_batch([[0.0, 0.0, 0.0]], ["d"])
        b2, e2 = self.t.submit_batch([[0.0, 0.0, 0.0]], ["e"])
        self.assertIsNone(e1)
        self.assertIsNone(e2)
        self.t.wait_until_idle(timeout=10)
        snap = self.t.state_snapshot()
        self.assertEqual(snap["model"]["classes"], ["a", "b", "c", "d", "e"])
        self.assertEqual(snap["model"]["version"], 2)
        ids = [b["id"] for b in snap["batches"]]
        self.assertEqual(ids, [b1["id"], b2["id"]])
        for b in snap["batches"]:
            self.assertEqual(b["status"], "done")
            self.assertEqual(b["table_version"], 2)
        self.assertEqual(snap["stats"]["param_updates_applied"], 2)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from app import create_app  # noqa: WPS433

        cls.app = create_app(
            TrainerConfig(
                feature_dim=3,
                initial_classes=("a", "b", "c"),
                default_delay_ms=50.0,
            )
        )
        cls.client = cls.app.test_client()

    def tearDown(self) -> None:
        self.app.extensions["trainer"].wait_until_idle(timeout=10)

    def test_state_endpoint_shape(self) -> None:
        r = self.client.get("/api/state")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn("model", data)
        self.assertIn("batches", data)
        self.assertIn("swaps", data)
        self.assertEqual(data["model"]["classes"], ["a", "b", "c"])

    def test_batch_endpoint(self) -> None:
        r = self.client.post(
            "/api/batches",
            json={"features": [[0.1, 0.2, 0.3]], "labels": ["a"], "delay_ms": 10},
        )
        self.assertEqual(r.status_code, 202)
        self.assertTrue(r.get_json()["ok"])

    def test_swap_endpoint_rejects_removal(self) -> None:
        r = self.client.post("/api/swaps", json={"classes": ["a", "b"]})
        self.assertEqual(r.status_code, 422)
        data = r.get_json()
        self.assertFalse(data["ok"])
        self.assertIn("removed", data["error"])

    def test_swap_endpoint_accepts_string_list(self) -> None:
        r = self.client.post("/api/swaps", json={"classes": ["a", "b", "c", "d"]})
        self.assertEqual(r.status_code, 202)
        self.assertTrue(r.get_json()["ok"])

    def test_invalid_json_body(self) -> None:
        r = self.client.post("/api/batches", data="nope", content_type="text/plain")
        self.assertEqual(r.status_code, 400)


class ModelTokenCacheTests(unittest.TestCase):
    """Change-marker / model-reading cache behaviour."""

    def tearDown(self) -> None:
        if getattr(self, "t", None) is not None:
            self.t.stop()

    def test_no_token_returns_full_original_shape(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        snap = self.t.state_snapshot()
        for key in (
            "model", "settings", "worker", "projection", "stats",
            "batches", "swaps", "latest_batch", "latest_swap",
        ):
            self.assertIn(key, snap)
        model = snap["model"]
        for key in (
            "weight_matrix", "momentum_matrix", "bias_vector",
            "momentum_bias_vector", "class_rows", "version", "classes",
        ):
            self.assertIn(key, model)
        self.assertFalse(snap["model_reused"])
        self.assertTrue(snap["model_token"])

    def test_unknown_token_returns_full_snapshot(self) -> None:
        self.t = make_trainer()
        snap = self.t.state_snapshot(client_token="deadbeef:999")
        self.assertFalse(snap["model_reused"])
        self.assertIn("model", snap)
        self.assertEqual(snap["model_token"], snap["model"]["token"])

    def test_hit_skips_model_payload_and_skips_reading_computation(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        full = self.t.state_snapshot()
        token = full["model_token"]

        # A second call with the current token must not build any reading.
        with mock.patch.object(
            self.t, "_build_model_reading", side_effect=AssertionError(
                "model reading must not be recomputed on a cache hit"
            )
        ):
            hit = self.t.state_snapshot(client_token=token)

        self.assertTrue(hit["model_reused"])
        self.assertNotIn("model", hit)
        self.assertEqual(hit["model_token"], token)
        # Lightweight sections are still present and fresh.
        for key in ("worker", "stats", "batches", "swaps", "projection"):
            self.assertIn(key, hit)

    def test_queue_only_change_is_visible_on_hit_without_new_model(self) -> None:
        self.t = make_trainer(default_delay_ms=500.0)
        token = self.t.state_snapshot()["model_token"]

        info, err = self.t.submit_batch(
            [[0.1, 0.2, 0.3]], ["a"], delay_ms=500
        )
        self.assertIsNone(err)
        # While the batch is still queued/running, the model is unchanged:
        # the hit response reflects queue state but carries no parameters.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            hit = self.t.state_snapshot(client_token=token)
            if hit["worker"]["pending_count"] > 0 or hit["worker"]["busy"]:
                break
            time.sleep(0.01)
        self.assertTrue(hit["model_reused"])
        self.assertNotIn("model", hit)
        self.assertTrue(hit["worker"]["busy"] or hit["worker"]["pending_count"])
        ids = [j["id"] for j in hit["worker"]["pending_jobs"]]
        if not hit["worker"]["busy"]:
            self.assertIn(info["id"], ids)

        self.t.wait_until_idle(timeout=15)
        # After the update the old token is stale: a full new model arrives.
        after = self.t.state_snapshot(client_token=token)
        self.assertFalse(after["model_reused"])
        self.assertIn("model", after)
        self.assertNotEqual(after["model_token"], token)
        # And the new token immediately starts hitting again.
        hit2 = self.t.state_snapshot(client_token=after["model_token"])
        self.assertTrue(hit2["model_reused"])
        self.assertNotIn("model", hit2)

    def test_training_update_forces_full_new_model(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        token1 = self.t.state_snapshot()["model_token"]
        info, err = self.t.submit_batch([[1.0, 0.0, 0.0]], ["a"])
        self.assertIsNone(err)
        self.t.wait_for_job(info["id"], timeout=10)

        snap = self.t.state_snapshot(client_token=token1)
        self.assertFalse(snap["model_reused"])
        self.assertIn("model", snap)
        self.assertEqual(snap["model_token"], snap["model"]["token"])
        # Parameters actually changed from the all-zero initial model.
        self.assertTrue(
            np.any(np.array(snap["model"]["weight_matrix"]) != 0.0)
        )
        self.assertEqual(snap["stats"]["param_updates_applied"], 1)

    def test_swap_forces_full_new_model(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        token1 = self.t.state_snapshot()["model_token"]
        swap, err = self.t.submit_swap(["a", "b", "c", "d"])
        self.assertIsNone(err)
        self.t.wait_for_job(swap["id"], timeout=10)

        snap = self.t.state_snapshot(client_token=token1)
        self.assertFalse(snap["model_reused"])
        self.assertEqual(snap["model"]["classes"], ["a", "b", "c", "d"])
        self.assertEqual(snap["model"]["version"], 2)
        self.assertNotEqual(snap["model_token"], token1)

    def test_full_snapshot_is_coherent_at_one_instant(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        info, err = self.t.submit_batch([[1.0, 0.0, 0.0]], ["a"])
        self.assertIsNone(err)
        self.t.wait_for_job(info["id"], timeout=10)
        snap = self.t.state_snapshot()
        # The model reading and the job record describe the same update.
        self.assertEqual(snap["model"]["version"],
                         snap["batches"][-1]["table_version"])
        self.assertEqual(snap["batches"][-1]["status"], "done")
        self.assertEqual(snap["stats"]["param_updates_applied"], 1)

    def test_concurrent_refreshes_share_one_reading(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        # Prime nothing: every thread asks for the current model at once.
        token = self.t._model.token
        barrier = threading.Barrier(6)
        calls = {"n": 0}
        orig = self.t._build_model_reading

        def counting_reading(state):
            calls["n"] += 1
            time.sleep(0.15)  # widen the window for the other threads
            return orig(state)

        results: list[dict] = []

        def worker() -> None:
            barrier.wait()
            results.append(self.t.state_snapshot())

        with mock.patch.object(
            self.t, "_build_model_reading", side_effect=counting_reading
        ):
            threads = [threading.Thread(target=worker) for _ in range(6)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=20)

        self.assertEqual(calls["n"], 1)
        self.assertEqual(len(results), 6)
        self.assertTrue(all(r["model_token"] == token for r in results))
        self.assertTrue(all(not r["model_reused"] for r in results))
        # All clients received identical parameter readings.
        first_w = results[0]["model"]["weight_matrix"]
        for r in results[1:]:
            self.assertEqual(r["model"]["weight_matrix"], first_w)
        # The cached reading is retained for subsequent hits.
        hit = self.t.state_snapshot(client_token=token)
        self.assertTrue(hit["model_reused"])

    def test_cache_holds_only_the_latest_model(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        first = self.t.state_snapshot()
        self.assertEqual(self.t._reading_cache._token, first["model_token"])
        previous_token = first["model_token"]

        for round_idx in range(5):
            info, err = self.t.submit_batch([[0.5, 0.5, 0.5]], ["b"])
            self.assertIsNone(err)
            self.t.wait_for_job(info["id"], timeout=10)
            # The model replacement evicts the cached reading immediately,
            # so stale generations never linger in the cache.
            self.assertIsNone(self.t._reading_cache._reading)
            snap = self.t.state_snapshot()
            # Exactly one slot, always describing the model now in effect.
            self.assertEqual(self.t._reading_cache._token,
                             self.t._model.token)
            self.assertEqual(self.t._reading_cache._reading["token"],
                             self.t._model.token)
            self.assertEqual(snap["model_token"], self.t._model.token)
            # The previous generation is not retrievable as a cache hit.
            stale = self.t.state_snapshot(client_token=previous_token)
            self.assertFalse(stale["model_reused"])
            self.assertIn("model", stale)
            # Serving the stale-marker request did not install a second slot.
            self.assertEqual(self.t._reading_cache._token,
                             self.t._model.token)
            previous_token = self.t._model.token

        self.assertEqual(self.t._generation, 6)

    def test_training_and_swap_proceed_while_reading_is_generated(self) -> None:
        self.t = make_trainer(default_delay_ms=0.0)
        token_before = self.t._model.token
        orig = self.t._build_model_reading
        submitted = threading.Event()

        def slow_reading(state):
            # While this runs, both a swap and a batch must be acceptable.
            # Submit only on the first generation; later calls are retries
            # against the already-replaced model and must converge.
            if not submitted.is_set():
                submitted.set()
                swap, serr = self.t.submit_swap(["a", "b", "c", "d"])
                self.assertIsNone(serr)
                batch, berr = self.t.submit_batch(
                    [[0.2, 0.3, 0.4]], ["d"]
                )
                self.assertIsNone(berr)
            out = orig(state)
            time.sleep(0.1)
            return out

        with mock.patch.object(
            self.t, "_build_model_reading", side_effect=slow_reading
        ):
            snap = self.t.state_snapshot(client_token="stale:1")

        # The reading built for the old model must have been discarded: the
        # returned snapshot matches whatever model is in effect at return.
        self.t.wait_until_idle(timeout=15)
        self.assertFalse(snap["model_reused"])
        current_token = self.t._model.token
        self.assertEqual(snap["model_token"], current_token)
        self.assertNotEqual(current_token, token_before)
        self.assertEqual(self.t._model.classes,
                         ("a", "b", "c", "d"))
        # The queued batch executed exactly once against the new table.
        self.assertEqual(
            self.t.state_snapshot(client_token=current_token)["stats"][
                "param_updates_applied"
            ],
            1,
        )
        # Cache never accumulated entries; only the latest token is cached.
        self.assertEqual(self.t._reading_cache._token, current_token)

    def test_stale_marker_after_restart_never_matches(self) -> None:
        t1 = make_trainer(default_delay_ms=0.0)
        try:
            token = t1.state_snapshot()["model_token"]
            self.assertTrue(token)
        finally:
            t1.stop()

        # A brand-new trainer simulates the process restart: new server id.
        self.t = make_trainer(default_delay_ms=0.0)
        self.assertNotEqual(self.t._server_id, token.split(":", 1)[0])
        snap = self.t.state_snapshot(client_token=token)
        self.assertFalse(snap["model_reused"])
        self.assertIn("model", snap)
        self.assertNotEqual(snap["model_token"], token)
        # The new server's own marker hits normally.
        hit = self.t.state_snapshot(client_token=snap["model_token"])
        self.assertTrue(hit["model_reused"])


class ApiTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from app import create_app  # noqa: WPS433

        cls.app = create_app(
            TrainerConfig(
                feature_dim=3,
                initial_classes=("a", "b", "c"),
                default_delay_ms=10.0,
            )
        )
        cls.client = cls.app.test_client()
        cls.trainer = cls.app.extensions["trainer"]

    def tearDown(self) -> None:
        self.trainer.wait_until_idle(timeout=10)

    def test_full_then_incremental_then_full_after_update(self) -> None:
        r = self.client.get("/api/state")
        self.assertEqual(r.status_code, 200)
        full = r.get_json()
        self.assertIn("model", full)
        token = full["model_token"]

        r = self.client.get("/api/state?model_token=" + token)
        hit = r.get_json()
        self.assertTrue(hit["model_reused"])
        self.assertNotIn("model", hit)

        # Header form is accepted as well.
        r = self.client.get("/api/state", headers={"X-Model-Token": token})
        self.assertTrue(r.get_json()["model_reused"])

        r = self.client.post(
            "/api/batches",
            json={"features": [[0.1, 0.2, 0.3]], "labels": ["a"],
                  "delay_ms": 0},
        )
        self.assertEqual(r.status_code, 202)
        self.trainer.wait_until_idle(timeout=10)

        r = self.client.get("/api/state?model_token=" + token)
        refreshed = r.get_json()
        self.assertFalse(refreshed["model_reused"])
        self.assertIn("model", refreshed)
        self.assertEqual(refreshed["model"]["token"],
                         refreshed["model_token"])

    def test_garbage_token_is_ignored(self) -> None:
        r = self.client.get("/api/state?model_token=not-a-real-marker")
        data = r.get_json()
        self.assertFalse(data["model_reused"])
        self.assertIn("model", data)


if __name__ == "__main__":
    unittest.main()
