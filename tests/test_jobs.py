"""Tests for the rainfall submission queue.

The queue is what makes submission durable rather than a promise: a submission
survives a restart and a runner completes whatever is pending. These tests use a
stubbed compute path, so the ERA5 read is the only thing not covered here.
"""

import json
import os
import tempfile
import unittest

import jobs
import rainfall


def _no_read():
    """A read source that never touches the network.

    ``source`` is the seam for the ERA5 read, so it must be callable: the
    rainfall path hands it straight to ``compute_series``, which calls it.
    """
    import numpy as np

    def read(grid, start, end):
        return (["2000-01"], np.zeros((1, 1, 1), dtype="float32"), {
            "expected_hours": 0, "valid_hours": 0,
            "months_kept": 1, "months_dropped": [], "min_coverage": 1.0,
        })

    return read


GEOM = {"type": "Polygon",
        "coordinates": [[[35.10, -1.55], [35.17, -1.55], [35.17, -1.48],
                         [35.10, -1.48], [35.10, -1.55]]]}


class _FakeCompute:
    """Stands in for the ERA5 read.

    Patches ``rainfall.compute_series`` rather than passing a ``source``: the
    ``source`` argument is a read source (a UnionReader over shared cells), not the
    computation, so stubbing it would not bypass the network.
    """

    def __init__(self, fail_keys=()):
        self.fail_keys = set(fail_keys)
        self.calls = []

    def __enter__(self):
        import unittest.mock

        def fake(geometry, **kwargs):
            key = rainfall.geometry_hash(geometry)
            self.calls.append((key, kwargs))
            if key in self.fail_keys:
                raise RuntimeError("ERA5 read failed")
            return {
                "processing_version": rainfall.RAINFALL_PROCESSING_VERSION,
                "indicator": "monthly_precipitation",
                "series": [{"month": "2020-01", "precip_mm": 2.0}],
                "grid_cells": 2,
            }

        self._patcher = unittest.mock.patch.object(rainfall, "compute_series", fake)
        self._patcher.start()
        return self

    def __exit__(self, *exc):
        self._patcher.stop()
        return False


class JobQueueTests(unittest.TestCase):
    def setUp(self):
        self.previous = os.environ.get("RAINFALL_CACHE_DIR")
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["RAINFALL_CACHE_DIR"] = self.tmp.name
        self.addCleanup(self._restore)
        self.addCleanup(self.tmp.cleanup)

    def _run(self, **kwargs):
        """Drive the now-async runner, with the ERA5 read stubbed out."""
        import asyncio

        return asyncio.run(jobs.run_pending(limit=5, source=_no_read(), **kwargs))

    def _restore(self):
        if self.previous is None:
            os.environ.pop("RAINFALL_CACHE_DIR", None)
        else:
            os.environ["RAINFALL_CACHE_DIR"] = self.previous

    def test_submission_records_the_window_it_was_asked_for(self):
        # The window used to reach only the pricing estimate, so every offline
        # job computed the hard default 2010-2026 whatever the reader asked for.
        # Both ends must travel with the job now.
        jobs.submit(GEOM, start="2024-01-01", end="2024-12-31")
        job = jobs.read_job(rainfall.geometry_hash(GEOM))
        self.assertEqual(job["start"], "2024-01-01")
        self.assertEqual(job["end"], "2024-12-31")

    def test_an_unseen_area_is_not_submitted(self):
        self.assertEqual(jobs.status_for(rainfall.geometry_hash(GEOM))["state"],
                         "not_submitted")

    def test_submitting_records_a_pending_job(self):
        state = jobs.submit(GEOM, label="test")
        self.assertEqual(state["state"], jobs.PENDING)
        self.assertEqual(len(state["cache_key"]), 32)
        self.assertEqual(jobs.pending_count(), 1)

    def test_submission_keeps_the_geometry_so_a_runner_needs_no_caller(self):
        jobs.submit(GEOM)
        job = jobs.read_job(rainfall.geometry_hash(GEOM))
        self.assertIn("geometry", job, "a runner must be able to compute without the caller")

    def test_resubmitting_does_not_queue_a_second_job(self):
        first = jobs.submit(GEOM)
        second = jobs.submit(GEOM)
        self.assertEqual(first["cache_key"], second["cache_key"])
        self.assertEqual(jobs.pending_count(), 1)

    def test_an_area_that_already_has_a_series_is_never_queued(self):
        key = rainfall.geometry_hash(GEOM)
        # A windowed payload that covers the default submit window
        # (2010-01-01 onwards) must be reported ready without queueing.
        rows = [{"month": f"{y:04d}-{m:02d}-01", "precip_mm": 2.0}
                for y in range(2010, 2027) for m in range(1, 13)]
        rainfall.write_cache(key, {
            "processing_version": rainfall.RAINFALL_PROCESSING_VERSION,
            "product": "rainfall",
            "series": rows,
            "window": {"start": "2010-01-01", "end": "2026-12-31"},
        })
        state = jobs.submit(GEOM, product="rainfall")
        self.assertEqual(state["state"], jobs.READY)
        self.assertEqual(jobs.pending_count(), 0)

    def test_a_narrower_stored_window_is_not_ready_for_a_wider_request(self):
        # The 1-year-then-5-year bug: a series computed for one window must
        # not answer for a wider one. Resubmitting with a wider window must
        # queue a recompute, not report ready.
        key = rainfall.geometry_hash(GEOM)
        rows = [{"month": f"2025-{m:02d}-01", "precip_mm": 10.0} for m in range(1, 13)]
        rainfall.write_cache(key, {
            "processing_version": rainfall.RAINFALL_PROCESSING_VERSION,
            "product": "rainfall",
            "series": rows,
            "window": {"start": "2025-01-01", "end": "2025-12-31"},
        })
        # same window is ready (purpose: guard the no-recompute path)
        same = jobs.submit(GEOM, start="2025-01-01", end="2025-12-31", product="rainfall")
        self.assertEqual(same["state"], jobs.READY)
        # Status before any new submit must not report ready for the wider window
        stale = jobs.status_for(key, start="2021-01-01", end="2025-12-31", product="rainfall")
        self.assertEqual(stale["state"], "not_submitted")
        # wider window queues
        wider = jobs.submit(GEOM, start="2021-01-01", end="2025-12-31", product="rainfall")
        self.assertEqual(wider["state"], jobs.PENDING,
                         "a 1-year series must not answer for a 5-year window")
        self.assertEqual(jobs.pending_count(), 1)

    def test_a_stale_ready_record_does_not_report_ready_for_an_uncovered_window(self):
        key = rainfall.geometry_hash(GEOM)
        rows = [{"month": f"2025-{m:02d}-01", "precip_mm": 10.0} for m in range(1, 13)]
        rainfall.write_cache(key, {
            "processing_version": rainfall.RAINFALL_PROCESSING_VERSION,
            "product": "rainfall",
            "series": rows,
            "window": {"start": "2025-01-01", "end": "2025-12-31"},
        })
        # status_for must not report ready for the wider window even though
        # the job record says ready
        status = jobs.status_for(key, start="2021-01-01", end="2025-12-31")
        self.assertEqual(status["state"], "not_submitted")

    def test_a_narrower_vegetation_artefact_is_not_ready_for_a_wider_request(self):
        # The artefact twin of the rainfall bug: a 1-year vegetation series
        # must not answer for a 5-year window.
        key = rainfall.geometry_hash(GEOM)
        jobs.write_artefact(key, "vegetation_series", {
            "status": "ok",
            "window": {"start": "2025-01-01", "end": "2025-12-31"},
            "series": [{"month": "2025-01", "value": 0.3}],
        })
        jobs.write_job({"cache_key": key, "indicator": "vegetation_series",
                        "state": jobs.READY,
                        "start": "2025-01-01", "end": "2025-12-31"})
        wider = jobs.submit(GEOM, indicator="vegetation_series",
                            start="2021-01-01", end="2025-12-31")
        self.assertEqual(wider["state"], jobs.PENDING)

    def test_the_cache_is_authoritative_over_a_stale_ready_record(self):
        key = rainfall.geometry_hash(GEOM)
        jobs.write_job({"cache_key": key, "state": jobs.READY})
        # The record says ready but the series is gone, for instance after a
        # deletion. Report what is true.
        self.assertEqual(jobs.status_for(key)["state"], "not_submitted")

    def test_the_queue_is_bounded(self):
        original = jobs.MAX_PENDING_JOBS
        jobs.MAX_PENDING_JOBS = 2
        try:
            for index in range(2):
                geom = {"type": "Polygon", "coordinates": [[[
                    35.10 + index, -1.55], [35.11 + index, -1.55],
                    [35.11 + index, -1.54], [35.10 + index, -1.54], [35.10 + index, -1.55]]]}
                jobs.submit(geom)
            rejected = jobs.submit(GEOM)
            self.assertEqual(rejected["state"], "rejected")
            self.assertIn(str(2), rejected["reason"])
        finally:
            jobs.MAX_PENDING_JOBS = original

    def test_a_runner_completes_a_queued_area_and_drops_the_polygon(self):
        jobs.submit(GEOM, label="test")
        with _FakeCompute() as runner:
            outcome = self._run()
        self.assertEqual(outcome["ready"], 1)
        self.assertEqual(outcome["failed"], 0)
        self.assertEqual(outcome["processed"], 1)
        self.assertEqual(len(runner.calls), 1)
        key = rainfall.geometry_hash(GEOM)
        self.assertEqual(jobs.status_for(key)["state"], jobs.READY)
        self.assertNotIn("geometry", jobs.read_job(key),
                         "the polygon is not needed once the series exists")

    def test_a_failing_area_is_recorded_and_does_not_stop_the_run(self):
        jobs.submit(GEOM)
        bad = {"type": "Polygon", "coordinates": [[[
            36.10, -1.55], [36.11, -1.55], [36.11, -1.54], [36.10, -1.54], [36.10, -1.55]]]}
        jobs.submit(bad)
        with _FakeCompute(fail_keys={rainfall.geometry_hash(bad)}):
            outcome = self._run()
        self.assertEqual(outcome["ready"], 1)
        self.assertEqual(outcome["failed"], 1)
        failed = jobs.read_job(rainfall.geometry_hash(bad))
        self.assertEqual(failed["state"], jobs.FAILED)
        self.assertIn("ERA5 read failed", failed["reason"])

    def test_the_runner_is_idempotent(self):
        jobs.submit(GEOM)
        self._run()
        again = self._run()
        self.assertEqual(again["processed"], 0, "completed work must not be redone")

    def test_the_runner_passes_the_requested_window_through(self):
        jobs.submit(GEOM, start="1997-01-01")
        with _FakeCompute() as runner:
            self._run()
        _key, kwargs = runner.calls[0]
        self.assertEqual(kwargs["start"], "1997-01-01")

    def test_a_running_job_is_not_claimed_again(self):
        jobs.submit(GEOM)
        first = jobs.claim_next()
        self.assertEqual(first["state"], jobs.RUNNING)
        self.assertIsNone(jobs.claim_next(), "a running job must not be double-claimed")

    def test_a_failed_job_can_be_retried_up_to_a_limit(self):
        key = rainfall.geometry_hash(GEOM)
        jobs.write_job({"cache_key": key, "state": jobs.FAILED,
                        "attempts": 1, "geometry": GEOM})
        self.assertIsNotNone(jobs.claim_next(retry_failed=True))
        jobs.write_job({"cache_key": key, "state": jobs.FAILED,
                        "attempts": 3, "geometry": GEOM})
        self.assertIsNone(jobs.claim_next(retry_failed=True), "a job that keeps failing is not retried forever")

    def test_a_job_record_without_a_geometry_fails_clearly(self):
        key = rainfall.geometry_hash(GEOM)
        jobs.write_job({"cache_key": key, "state": jobs.PENDING, "indicator": "rainfall"})
        outcome = self._run()
        self.assertEqual(outcome["failed"], 1)
        self.assertIn("no geometry", jobs.read_job(key)["reason"])

    def test_dropping_a_job_removes_the_record(self):
        jobs.submit(GEOM)
        key = rainfall.geometry_hash(GEOM)
        self.assertTrue(jobs.drop(key))
        self.assertIsNone(jobs.read_job(key))
        self.assertFalse(jobs.drop(key), "dropping twice is not an error")

    def test_job_records_are_valid_json_on_disk(self):
        jobs.submit(GEOM, label="with spaces and / slashes")
        key = rainfall.geometry_hash(GEOM)
        payload = json.loads(jobs.job_path(key).read_text())
        self.assertEqual(payload["label"], "with spaces and / slashes")
        self.assertEqual(payload["v"], jobs.JOB_VERSION)


if __name__ == "__main__":
    unittest.main()


class PublishResilienceTests(unittest.TestCase):
    """A store outage must not fail work that already succeeded."""

    def setUp(self):
        self.previous = os.environ.get("RAINFALL_CACHE_DIR")
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["RAINFALL_CACHE_DIR"] = self.tmp.name
        self.addCleanup(self._restore)
        self.addCleanup(self.tmp.cleanup)

    def _restore(self):
        for key in ("RAINFALL_CACHE_DIR", rainfall.REMOTE_URI_ENV):
            if os.environ.get(key) is None:
                os.environ.pop(key, None)

    def _run(self, **kwargs):
        """Drive the async runner with the read and the store stubbed out."""
        import asyncio

        return asyncio.run(jobs.run_pending(limit=5, source=_no_read(), **kwargs))

    def test_publish_reports_failure_instead_of_raising(self):
        import unittest.mock

        os.environ[rainfall.REMOTE_URI_ENV] = "s3://bucket/prefix"

        class Broken:
            def upload_file(self, *_a, **_kw):
                raise OSError("object store unreachable")

        patcher = unittest.mock.patch.object(rainfall, "_s3_client", lambda: Broken())
        patcher.start()
        self.addCleanup(patcher.stop)
        rainfall.write_cache("a" * 32, {"processing_version": rainfall.RAINFALL_PROCESSING_VERSION})
        self.assertFalse(rainfall.publish("a" * 32), "an upload failure must be reported, not raised")

    def test_publish_is_false_when_no_remote_is_configured(self):
        os.environ.pop(rainfall.REMOTE_URI_ENV, None)
        rainfall.write_cache("b" * 32, {"processing_version": rainfall.RAINFALL_PROCESSING_VERSION})
        self.assertFalse(rainfall.publish("b" * 32))

    def test_a_job_stays_ready_when_only_the_upload_fails(self):
        import unittest.mock

        from tests.test_rainfall import _StubClient  # noqa: F401  (import check)

        os.environ[rainfall.REMOTE_URI_ENV] = "s3://bucket/prefix"
        geom = {"type": "Polygon", "coordinates": [[[
            35.10, -1.55], [35.11, -1.55], [35.11, -1.54], [35.10, -1.54], [35.10, -1.55]]]}

        class Broken:
            def upload_file(self, *_a, **_kw):
                raise OSError("object store unreachable")

        def fake(geometry, **kwargs):
            return {
                "processing_version": rainfall.RAINFALL_PROCESSING_VERSION,
                "indicator": "monthly_precipitation",
                "series": [{"month": "2020-01", "precip_mm": 2.0}],
            }

        compute = unittest.mock.patch.object(rainfall, "compute_series", fake)
        client = unittest.mock.patch.object(rainfall, "_s3_client", lambda: Broken())
        compute.start(); client.start()
        self.addCleanup(compute.stop); self.addCleanup(client.stop)

        jobs.submit(geom)
        outcome = self._run(publish=True)
        self.assertEqual(outcome["ready"], 1, "a store outage must not fail a completed job")
        self.assertEqual(outcome["failed"], 0)
        key = rainfall.geometry_hash(geom)
        self.assertIsNotNone(rainfall.read_cache(key, "chirps"), "the series is still usable locally")
        self.assertFalse(jobs.read_job(key)["published"], "and the job records that it was not uploaded")

    def test_modules_of_one_boundary_are_computed_overlapped(self):
        # Four modules for one boundary used to be claimed and computed strictly
        # one after another, so a county whose four reads took a few minutes each
        # took the sum, not the longest. The claim is still serial -- that is what
        # stops two workers doing the same work -- but the computing overlaps,
        # because a MODIS read is a network wait and a waiting thread could be
        # reading a different month for a different module.
        import asyncio
        import os
        import time

        started = []

        async def slow(_job, **_kw):
            started.append(time.monotonic())
            await asyncio.sleep(0.4)
            return {"processed": 1, "ready": 1, "failed": 0, "skipped": 0}

        import jobs

        def make(indicator):
            return jobs.submit(GEOM, indicator=indicator)

        for indicator in ("rainfall",):
            make(indicator)
        # Claim four, then hand them to the real runner with the compute body
        # stubbed, so what is under test is the overlap and nothing else.
        original = jobs._compute_job
        jobs._compute_job = slow  # type: ignore[assignment]
        try:
            os.environ["JOBS_CONCURRENCY"] = "3"
            for indicator in ("dem", "landcover", "ndvi", "vegetation_series"):
                jobs.submit(GEOM, indicator=indicator)
            wall = time.monotonic()
            outcome = asyncio.run(jobs.run_pending(limit=10, publish=False))
            elapsed = time.monotonic() - wall
        finally:
            jobs._compute_job = original  # type: ignore[assignment]
            os.environ.pop("JOBS_CONCURRENCY", None)

        self.assertEqual(outcome["ready"], 5, "every queued module was computed")
        self.assertEqual(len(started), 5)
        # Overlapped means the fourth starts before the first has finished:
        # strictly sequential would push it past 1.6 s.
        self.assertLess(started[3] - started[0], 1.2,
                        "five 0.4 s jobs should overlap, not queue end to end")
        self.assertLess(elapsed, 1.6, "the wall clock should track the longest path, not the sum")

    def test_a_queued_job_is_reported_as_queued_not_as_not_submitted(self):
        # status_for defaults to the rainfall indicator, so submit() used to
        # return the rainfall record for the area rather than the job it had just
        # written. A DEM job queued successfully therefore replied
        # "not_submitted", which is the whole reading room's modules -- and it also
        # stopped the backend's autorun, which gates on state == pending.
        import jobs

        key = rainfall.geometry_hash(GEOM)
        for indicator in ("dem", "landcover", "ndvi", "vegetation_series"):
            jobs.drop(key, indicator)
        try:
            for indicator in ("dem", "landcover", "ndvi", "vegetation_series"):
                state = jobs.submit(GEOM, indicator=indicator)
                self.assertEqual(
                    state["state"], jobs.PENDING,
                    f"{indicator} was queued but reported as {state['state']!r}")
                self.assertEqual(
                    state.get("indicator"), indicator,
                    f"{indicator} answered about {state.get('indicator')!r}")
        finally:
            for indicator in ("dem", "landcover", "ndvi", "vegetation_series"):
                jobs.drop(key, indicator)


class ArtefactCoverageTests(unittest.TestCase):
    """A ready artefact must be reported ready for the window it can answer.

    The queue used to compare the requested start year (2025) with the
    published land-cover year (2023), so a ready artefact was reported
    not_submitted forever and the client re-queued it on every poll.
    """

    def test_landcover_2023_answers_a_2025_2026_window(self):
        payload = {"year": 2023,
                   "window": {"start": "2023-01-01", "end": "2023-12-31"}}
        self.assertTrue(jobs.artefact_covers(
            payload, "landcover", "2025-11-11", "2026-11-11"))

    def test_landcover_2023_does_not_answer_a_2020_window(self):
        payload = {"year": 2023,
                   "window": {"start": "2023-01-01", "end": "2023-12-31"}}
        self.assertFalse(jobs.artefact_covers(
            payload, "landcover", "2020-01-01", "2020-12-31"))

    def test_history_2023_answers_a_2025_2026_window(self):
        payload = {"window": {"start": "2023-01-01", "end": "2023-12-31"},
                   "series": [{"year": 2023}]}
        self.assertTrue(jobs.artefact_covers(
            payload, "landcover_history", "2025-11-11", "2026-11-11"))

    def test_history_2023_does_not_answer_a_full_2017_2023_request(self):
        payload = {"window": {"start": "2023-01-01", "end": "2023-12-31"},
                   "series": [{"year": 2023}]}
        self.assertFalse(jobs.artefact_covers(
            payload, "landcover_history", "2017-01-01", "2023-12-31"))

    def test_history_requested_window_covers_a_missing_year(self):
        # The worker records what it was asked for. A year with no imagery is
        # absent from the series but must not make the artefact look unfinished.
        payload = {
            "requested_window": {"start": "2010-01-01", "end": "2026-11-11"},
            "window": {"start": "2018-01-01", "end": "2023-12-31"},
            "series": [{"year": 2018}, {"year": 2023}],
        }
        self.assertTrue(jobs.artefact_covers(
            payload, "landcover_history", "2017-01-01", "2023-12-31"))


class LandcoverYearRangeTests(unittest.TestCase):
    def test_a_window_past_the_extent_clamps_to_the_latest_published_year(self):
        from indicators import landcover_year_range
        self.assertEqual(landcover_year_range("2025-11-11", "2026-11-11"), (2023, 2023))

    def test_a_historical_window_keeps_its_years(self):
        from indicators import landcover_year_range
        self.assertEqual(landcover_year_range("2017-01-01", "2020-12-31"), (2017, 2020))

    def test_a_wide_window_clamps_to_the_published_extent(self):
        from indicators import landcover_year_range
        self.assertEqual(landcover_year_range("2010-01-01", "2026-11-11"), (2017, 2023))


class ArtefactReadinessTests(unittest.TestCase):
    """A failed artefact must not be reported as ready.

    The Mara journey exposed this: NDVI's stored artefact had status
    "unavailable", but submit/status_for reported it ready because the
    window-less payload "covered"; /context then correctly omitted it, so the
    reader saw "ready" and "not yet available" at the same time.
    """

    def setUp(self):
        self.previous = os.environ.get("RAINFALL_CACHE_DIR")
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["RAINFALL_CACHE_DIR"] = self.tmp.name

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("RAINFALL_CACHE_DIR", None)
        else:
            os.environ["RAINFALL_CACHE_DIR"] = self.previous
        self.tmp.cleanup()

    def test_a_failed_artefact_is_not_ready(self):
        key = "a" * 32
        jobs.write_artefact(key, "ndvi", {
            "status": "unavailable", "indicator": "ndvi",
        })
        self.assertFalse(jobs._artefact_ready(key, "ndvi", "2025-11-13", "2026-11-12"))
        status = jobs.status_for(key, indicator="ndvi",
                                 start="2025-11-13", end="2026-11-12")
        self.assertNotEqual(status["state"], "ready")

    def test_an_ok_artefact_is_ready(self):
        key = "b" * 32
        jobs.write_artefact(key, "ndvi", {
            "status": "ok", "indicator": "ndvi",
        })
        self.assertTrue(jobs._artefact_ready(key, "ndvi", "2025-11-13", "2026-11-12"))
        status = jobs.status_for(key, indicator="ndvi",
                                 start="2025-11-13", end="2026-11-12")
        self.assertEqual(status["state"], "ready")
