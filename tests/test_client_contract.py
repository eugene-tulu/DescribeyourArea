"""The seam between the rebuilt client and the backend, plus the product spine.

The route scan is a text scan on purpose: it runs in the backend suite with no
Node toolchain and fails the first time the browser asks for a route the server
does not serve. The product tests assert the things the rebuild is built around:
one studio flow, all five sources, source-traced exports, the Evidence Room and
the pitch in our absence.
"""

import re
import unittest
from pathlib import Path

import main

CLIENT_ROOT = Path(__file__).resolve().parent.parent / "client"
REPO_ROOT = Path(__file__).resolve().parent.parent
CLIENT_PRESENT = CLIENT_ROOT.is_dir()
requires_client = unittest.skipUnless(
    CLIENT_PRESENT,
    "client sources are not present (the backend image ships no frontend)",
)


def _base_expression(expr: str) -> bool:
    return expr in {"backendUrl", "base", "backendBase"}


def _call_text(text: str, open_paren: int) -> str:
    depth = 0
    quote = ""
    escaped = False
    for index in range(open_paren, len(text)):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in "'\"`":
            quote = char
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[open_paren:index + 1]
    return text[open_paren:open_paren + 900]


def client_calls() -> list[tuple[str, str, str]]:
    calls = []
    for path in sorted(CLIENT_ROOT.rglob("*.ts*")):
        if "node_modules" in path.parts or ".next" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"fetch\(\s*", text):
            call = _call_text(text, match.end() - 1)
            url = re.search(r"`?\$\{([A-Za-z][A-Za-z0-9_]*)\}(/[A-Za-z0-9_/${}.:-]*)", call)
            if not url or not _base_expression(url.group(1)):
                continue
            route = url.group(2).split("?")[0]
            method_match = re.search(r"method:\s*['\"]([A-Z]+)['\"]", call)
            method = method_match.group(1) if method_match else "GET"
            calls.append((method, _normalise(route), path.relative_to(CLIENT_ROOT.parent).as_posix()))
    return calls


def _normalise(route: str) -> str:
    route = re.sub(r"\$\{[^}]+\}", "*", route)
    route = re.sub(r"\{[^}]+\}", "*", route)
    return route.rstrip("/") or "/"


def server_routes() -> set[tuple[str, str]]:
    return {
        (method, _normalise(route.path))
        for route in main.app.routes
        for method in getattr(route, "methods", set()) or set()
        if method not in ("HEAD", "OPTIONS")
    }


@requires_client
class ClientServerContractTests(unittest.TestCase):
    def test_the_scan_finds_the_client_calls(self):
        calls = client_calls()
        self.assertGreaterEqual(len(calls), 12,
                               "the scan stopped matching the client's fetch style")

    def test_every_client_call_resolves_to_a_server_route(self):
        routes = server_routes()

        def resolves(method: str, route: str) -> bool:
            if (method, route) in routes:
                return True
            pattern = "^" + re.escape(route).replace(r"\*", "[^/]+") + "$"
            return any(server_method == method and re.match(pattern, server_route)
                       for server_method, server_route in routes)

        missing = sorted({
            f"{method} {route}  ({where})"
            for method, route, where in client_calls()
            if not resolves(method, route)
        })
        self.assertEqual(missing, [], "client calls routes the server does not serve:\n  " + "\n  ".join(missing))


class RouteBehaviourTests(unittest.TestCase):
    def setUp(self):
        import os
        import tempfile
        from fastapi.testclient import TestClient

        self.previous = {k: os.environ.get(k) for k in ("RAINFALL_CACHE_DIR",)}
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["RAINFALL_CACHE_DIR"] = self.tmp.name
        self.client = TestClient(main.app)
        self.addCleanup(self._restore)
        self.addCleanup(self.tmp.cleanup)

    def _restore(self):
        import os
        for key, value in self.previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    KEY = "a" * 32

    def test_get_rainfall_answers_a_cache_key(self):
        response = self.client.get(f"/rainfall?cache_key={self.KEY}")
        self.assertEqual(response.status_code, 200, response.text[:200])
        body = response.json()
        self.assertEqual(body["cache_key"], self.KEY)
        self.assertEqual(body["rainfall"]["status"], "not_computed")

    def test_get_rainfall_still_refuses_a_malformed_key(self):
        for bad in ("nope", "A" * 32, "a" * 31, "../../etc/passwd"):
            response = self.client.get(f"/rainfall?cache_key={bad}")
            self.assertEqual(response.status_code, 422, f"{bad!r} was accepted")

    def test_get_and_post_agree_for_the_same_key(self):
        get = self.client.get(f"/rainfall?cache_key={self.KEY}").json()
        post = self.client.post("/rainfall", json={"cache_key": self.KEY}).json()
        self.assertEqual(get["rainfall"], post["rainfall"])

    def test_status_reports_the_module_asked_about(self):
        import jobs

        key = "b" * 32
        jobs.write_job({
            "cache_key": key, "indicator": "vegetation_series",
            "state": "running", "submitted_at": "2026-09-28T00:00:00+00:00",
        })
        try:
            response = self.client.get(
                f"/rainfall/status?cache_key={key}&indicator=vegetation_series")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["submission"]["indicator"], "vegetation_series")
            other = self.client.get(
                f"/rainfall/status?cache_key={key}&indicator=rainfall").json()
            self.assertNotEqual(other["submission"].get("state"), "running")
        finally:
            jobs.drop(key, "vegetation_series")

    def test_status_still_defaults_to_rainfall(self):
        response = self.client.get(f"/rainfall/status?cache_key={self.KEY}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["submission"].get("indicator", "rainfall"), "rainfall")


@requires_client
class StudioContractTests(unittest.TestCase):
    @property
    def page(self) -> str:
        return (CLIENT_ROOT / "app" / "app" / "page.tsx").read_text(encoding="utf-8")

    @property
    def reading(self) -> str:
        return (CLIENT_ROOT / "components" / "StudioReading.tsx").read_text(encoding="utf-8")

    @property
    def pack(self) -> str:
        return (CLIENT_ROOT / "components" / "StudioPackPreview.tsx").read_text(encoding="utf-8")

    def test_the_studio_requests_all_five_sources_in_one_reading(self):
        for dataset in ("dem", "landcover", "landcover_history", "ndvi", "rainfall"):
            self.assertIn(dataset, self.page)
        self.assertIn("include_ndvi: 'true'", self.page)
        self.assertIn("/generate-context", self.page)

    def test_offline_plan_and_submit_carry_the_indicator_in_the_body(self):
        self.assertIn("/rainfall/plan", self.page)
        self.assertIn("/rainfall/submit", self.page)
        self.assertIn("indicator: DATASETS.join(',')", self.page)
        self.assertIn("indicator,", self.page)
        self.assertIn("product: rainProduct", self.page)

    def test_queued_results_are_read_from_stored_artefacts(self):
        self.assertIn("/context?", self.page)
        self.assertIn("fetchContextArtefacts", self.page)
        self.assertIn("/rainfall/status", self.page)

    def test_changing_area_or_window_clears_the_previous_reading(self):
        body = self.page.split("const clearReading")[1][:700]
        for piece in ("setSummary(null)", "setPhase('idle')", "setOffline(null)", "setActiveCacheKey(null)"):
            self.assertIn(piece, body)

    def test_the_window_states_what_it_governs(self):
        flat = " ".join(self.page.split())
        self.assertIn("The window is inclusive", flat)
        self.assertIn("Land-cover history uses the annual series", flat)

    def test_errors_are_announced_and_retryable(self):
        self.assertIn('role="alert"', self.page)
        self.assertIn("Try again", self.page)

    def test_a_user_can_withdraw_their_areas_cached_series(self):
        self.assertIn("/rainfall/forget", self.page)
        self.assertIn("forgetArea", self.page)
        source = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
        start = source.index("async def forget_my_area(")
        handler = source[start:source.index("\n@app", start)]
        self.assertNotIn("require_admin_key", handler)

    def test_background_merges_refresh_confidence_and_caveats(self):
        studio = (CLIENT_ROOT / "lib" / "studio.ts").read_text(encoding="utf-8")
        self.assertIn("export function normalizeSummary", studio)
        self.assertIn("no_precomputed", studio)
        self.assertIn("liveSummary", self.page)
        self.assertIn("liveSummary.confidence?.label", self.page)

    def test_workspace_links_restore_area_and_window(self):
        workspace = (CLIENT_ROOT / "app" / "workspace" / "page.tsx").read_text(encoding="utf-8")
        for param in ("params.set('window_start'", "params.set('window_end'", "workspace_project: project.id", "params.set('product'"):
            self.assertIn(param, workspace)
        self.assertNotIn("area: JSON.stringify", workspace,
                         "a saved site must be restored by id, not by embedding its outline in the URL")
        self.assertIn("/v1/workspace/projects/${projectId}", self.page)
        self.assertIn("restoredReadingRef.current = true", self.page)
        self.assertIn("autoQueueRef.current = true", self.page)
        self.assertIn("customStart", self.page)
        self.assertIn("geometryAreaKm2", self.page)
        self.assertIn("autoReadRef.current = true", self.page)

    def test_reviewer_page_is_read_only_and_carries_findings_and_limits(self):
        reviewer = (CLIENT_ROOT / "app" / "d" / "[id]" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("readOnly", reviewer)
        self.assertIn("buildFindings", reviewer)
        self.assertIn("Limits and caveats", reviewer)
        self.assertIn("/report.pdf", reviewer)
        self.assertIn("overflow-x-hidden", reviewer)
        map_component = (CLIENT_ROOT / "components" / "MapComponent.tsx").read_text(encoding="utf-8")
        self.assertIn("if (!readOnly)", map_component)

    def test_workspace_visuals_and_ranking_are_wired(self):
        workspace = (CLIENT_ROOT / "app" / "workspace" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("Not read yet", workspace)
        self.assertIn("Copy reviewer link", workspace)
        self.assertIn("Remove site", workspace)
        self.assertIn("Your sites", workspace)
        self.assertIn("Portfolio map", workspace)
        self.assertIn("Read a new area", workspace)
        self.assertIn("Compare sites", workspace)
        self.assertIn("PortfolioMap", workspace)
        self.assertIn("SiteGlyph", workspace)
        library = (CLIENT_ROOT / "lib" / "portfolio.ts").read_text(encoding="utf-8")
        self.assertIn("export function readinessOf", library)
        self.assertIn("Sources read", library)
        self.assertIn("Confidence grades", library)
        self.assertIn("Field observations", library)
        ranking = (CLIENT_ROOT / "components" / "PortfolioRanking.tsx").read_text(encoding="utf-8")
        self.assertIn("How readiness is built", ranking)
        self.assertIn("not a score of", ranking)
        self.assertIn("ecological value", ranking)
        self.assertIn("Ranked by", ranking)
        map_component = (CLIENT_ROOT / "components" / "PortfolioMap.tsx").read_text(encoding="utf-8")
        self.assertIn("setWorkerUrl('/maplibre-gl-worker.mjs')", map_component)
        self.assertIn("portfolio-pin", map_component)
        glyph = (CLIENT_ROOT / "components" / "SiteGlyph.tsx").read_text(encoding="utf-8")
        self.assertIn("shape.type === 'Feature'", glyph)

    def test_landing_and_samples_lead_with_visuals(self):
        landing = (CLIENT_ROOT / "app" / "page.tsx").read_text(encoding="utf-8")
        for marker in ("HeroPreview", "eastern-cape-dashboard.webp", "VisualProofSection", "SampleTrioSection"):
            self.assertIn(marker, landing)
        # Real product clarity and restraint: the first screen says what it is,
        # how it works, and uses a real reading rather than a decorative mockup.
        for marker in (
            "Environmental baselines,",
            "ready for review.",
            "Baseline Pack",
            "Evidence Room",
            "Define the site",
            "Get the reading",
            "Share and keep it",
            "Actual reading · O.R. Tambo",
        ):
            self.assertIn(marker, landing)
        for gimmick in ("CountUp", "SpotlightCard", "word-rise", "obs_014"):
            self.assertNotIn(gimmick, landing)
        # Map-led visuals: the landing and samples use real reviewer map captures.
        self.assertIn("land-cover map over satellite imagery", landing)
        self.assertIn("Reviewer dashboard map of", landing)
        self.assertIn("dashboard.webp", landing)
        header = (CLIENT_ROOT / "components" / "SiteHeader.tsx").read_text(encoding="utf-8")
        self.assertIn("label: 'Library'", header)
        self.assertNotIn("label: 'Pitch it'", header)
        self.assertIn("site-header", header)
        self.assertTrue((CLIENT_ROOT / "public" / "images" / "hero-map-change.webp").exists())
        self.assertTrue((CLIENT_ROOT / "public" / "images" / "hero-map-ndvi.webp").exists())
        slideshow = (CLIENT_ROOT / "components" / "SampleSlideshow.tsx").read_text(encoding="utf-8")
        self.assertIn("-dashboard.webp", slideshow)
        self.assertIn("Open reviewer view", slideshow)
        self.assertIn("slide-progress", slideshow)
        for name in ("greater-mara", "eastern-cape", "xingu"):
            self.assertTrue((CLIENT_ROOT / "public" / "samples" / f"{name}-dashboard.webp").exists(),
                            f"missing dashboard capture {name}-dashboard.webp")
            self.assertTrue((CLIENT_ROOT / "public" / "samples" / f"{name}-pack.pdf").exists())
        motion = (CLIENT_ROOT / "components" / "Motion.tsx").read_text(encoding="utf-8")
        for marker in ("export function Reveal", "export function CountUp", "export function SpotlightCard"):
            self.assertIn(marker, motion)

    def test_header_autodetects_session_and_footer_has_trust_links(self):
        header = (CLIENT_ROOT / "components" / "SiteHeader.tsx").read_text(encoding="utf-8")
        footer = (CLIENT_ROOT / "components" / "SiteFooter.tsx").read_text(encoding="utf-8")
        self.assertIn("/v1/auth/me", header)
        self.assertIn("/contact", footer)
        self.assertIn("/privacy", footer)
        self.assertIn("/terms", footer)
        for route in ("contact", "privacy", "terms"):
            self.assertTrue((CLIENT_ROOT / "app" / route / "page.tsx").exists())

    def test_reading_shows_the_four_questions_and_evidence_register(self):
        builder = (CLIENT_ROOT / "lib" / "studio.ts").read_text(encoding="utf-8")
        for phrase in ("What is here", "What changed", "How confident we are", "What is missing"):
            self.assertIn(phrase, builder)
        self.assertIn("buildFindings", self.reading)
        self.assertIn("Evidence register", self.reading)
        self.assertIn("Caveats in this reading", self.reading)
        self.assertIn("FieldDataPanel", self.reading)

    def test_the_pack_has_pdf_csv_json_and_manifest(self):
        self.assertIn("${backendBase}/v1/report", self.pack)
        self.assertIn("method: 'POST'", self.pack)
        self.assertIn('records', self.pack)
        self.assertIn("buildSeriesCsv", self.pack)
        self.assertIn("buildEvidenceManifest", self.pack)
        self.assertIn("schema: 'geocontext.baseline-reading.v1'", self.pack)
        self.assertIn("area_km2: areaKm2", self.pack)
        self.assertIn("/v1/leads", self.pack)
        self.assertIn("source: 'pack_order'", self.pack)

    def test_land_cover_change_is_visible_in_the_map_layers(self):
        self.assertIn("landcover_change", self.page)
        self.assertIn("landcoverLegend", self.page)

    def test_the_toaster_is_mounted(self):
        layout = (CLIENT_ROOT / "app" / "layout.tsx").read_text(encoding="utf-8")
        self.assertIn("<Toaster />", layout)
        self.assertTrue((CLIENT_ROOT / "components" / "Toaster.tsx").exists())


@requires_client
class ProductSurfaceTests(unittest.TestCase):
    def test_one_home_route_and_one_design_system(self):
        root = (CLIENT_ROOT / "app" / "page.tsx").read_text(encoding="utf-8")
        home = (CLIENT_ROOT / "app" / "home" / "page.tsx").read_text(encoding="utf-8")
        portfolio = (CLIENT_ROOT / "app" / "portfolio" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("redirect('/')", home)
        self.assertIn("redirect('/workspace')", portfolio)
        self.assertIn("SiteHeader", root)
        self.assertIn("LeadMagnetCard", root)
        self.assertNotIn("theme-dossier", root)
        self.assertNotIn("Book a demo", root)

    def test_middleware_keeps_one_home_route(self):
        middleware = (CLIENT_ROOT / "middleware.ts").read_text(encoding="utf-8")
        self.assertNotIn("new URL('/home'", middleware)
        self.assertNotIn('rewrite(new URL("/home"', middleware)
        self.assertIn("searchParams.has('workspace_project')", middleware)

    def test_lead_capture_and_guide_exist(self):
        magnet = (CLIENT_ROOT / "components" / "LeadMagnetCard.tsx").read_text(encoding="utf-8")
        self.assertIn("/v1/leads", magnet)
        self.assertIn("Reviewer", magnet)
        self.assertIn("Baseline Checklist", magnet)
        self.assertTrue((CLIENT_ROOT / "public" / "lead-magnet" / "reviewer-baseline-checklist.pdf").exists())

    def test_pricing_has_one_clear_offer_and_no_contradictions(self):
        pricing = (CLIENT_ROOT / "app" / "pricing" / "page.tsx").read_text(encoding="utf-8")
        for value in ("$2,500", "monthly: 500", "annual: 5000", "monthly: 1500", "annual: 15000", "two months free", "14-day trial"):
            self.assertIn(value, pricing)
        self.assertIn("plan.monthly.toLocaleString()", pricing)
        self.assertIn("plan.annual.toLocaleString()", pricing)
        self.assertIn("Not live yet", pricing)
        self.assertIn("SSO/SAML", pricing)
        self.assertIn("DRAFT", pricing)
        self.assertIn("/contact?plan=", pricing)
        self.assertIn("NotForBlock", pricing)
        self.assertIn("UncomfortableQuestions", pricing)
        self.assertIn("pageMetadata", pricing)
        self.assertIn("faqJsonLd", pricing)
        self.assertIn("What you are actually comparing", pricing)
        self.assertIn("reviewer links are free and unlimited", pricing)
        self.assertIn("Space Intelligence", pricing)
        for contradiction in ("Unlimited insights", "verifier-approved", "guaranteed"):
            self.assertNotIn(contradiction, pricing)

    def test_sample_packs_cover_three_regions_with_limits(self):
        page = (CLIENT_ROOT / "app" / "sample" / "page.tsx").read_text(encoding="utf-8")
        slideshow = (CLIENT_ROOT / "components" / "SampleSlideshow.tsx").read_text(encoding="utf-8")
        samples = (CLIENT_ROOT / "lib" / "samples.ts").read_text(encoding="utf-8")
        self.assertIn("Real boundary", slideshow)
        self.assertIn("What it is not", page)
        self.assertIn("geocontext.evidence-manifest.v1", samples)
        self.assertIn("Evidence register", slideshow)
        for region in ("Greater Mara", "O.R. Tambo", "Brasil Novo"):
            self.assertIn(region, samples)
        self.assertIn("Download PDF", slideshow)
        for name in ("greater-mara", "eastern-cape", "xingu"):
            for suffix in ("pack.pdf", "series.csv", "reading.json", "manifest.json"):
                self.assertTrue((CLIENT_ROOT / "public" / "samples" / f"{name}-{suffix}").exists(),
                                f"missing sample download {name}-{suffix}")

    def test_pitch_in_absence_exists_on_site_and_in_docs(self):
        pitch = (CLIENT_ROOT / "app" / "pitch" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("Pitch it without us", pitch)
        self.assertIn("When a capital raise, loan, verification or disclosure deadline arrives", pitch)
        self.assertIn("What is it not", pitch)
        self.assertTrue((REPO_ROOT / "docs" / "PITCH_IN_ABSENCE.md").exists())
        research = (REPO_ROOT / "docs" / "ICP_RESEARCH.md").read_text(encoding="utf-8")
        self.assertIn("The problem that comes next", research)
        self.assertIn("60%", research)
        self.assertIn("RMI", research)

    def test_basemaps_stay_keyless_and_default_to_hybrid(self):
        basemaps = (CLIENT_ROOT / "lib" / "basemaps.ts").read_text(encoding="utf-8")
        for marker in ("apiKey", "accessToken", "maptiler", "mapbox://", "Mapbox"):
            self.assertNotIn(marker, basemaps)
        for host in ("server.arcgisonline.com", "tile.openstreetmap.org"):
            self.assertIn(host, basemaps)
        for page in ("app/app/page.tsx", "app/d/[id]/page.tsx"):
            source = (CLIENT_ROOT / page).read_text(encoding="utf-8")
            self.assertIn("useState<BasemapId>('hybrid')", source)

    def test_frontend_docker_build_does_not_root_the_project_at_app(self):
        # Next resolves the project root against the App Router directory named
        # "app"; building from /app made / render the /app page. /src avoids it.
        dockerfile = (CLIENT_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertNotIn("WORKDIR /app", dockerfile)
        self.assertIn("WORKDIR /src", dockerfile)
        self.assertIn("/src/.next/standalone", dockerfile)

    def test_maplibre_worker_is_addressed_explicitly(self):
        component = (CLIENT_ROOT / "components" / "MapComponent.tsx").read_text(encoding="utf-8")
        package = (CLIENT_ROOT / "package.json").read_text(encoding="utf-8")
        self.assertIn("setWorkerUrl('/maplibre-gl-worker.mjs')", component)
        self.assertIn("maplibre-gl-worker.mjs", package)


class TemporalScopeBackendTests(unittest.TestCase):
    def test_vegetation_search_uses_the_window(self):
        source = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
        start = source.index("async def compute_vegetation_index(")
        vegetation = source[start:source.index("\n@app", start)]
        self.assertIn("window_start", vegetation)
        self.assertIn("_search_items(bbox, sensor, bounded_scenes, window_start, window_end)", vegetation)

    def test_rainfall_summary_is_whole_record_until_changed_deliberately(self):
        import rainfall
        self.assertNotIn("window", rainfall.describe.__code__.co_varnames)


if __name__ == "__main__":
    unittest.main()


class UnsellAndEducationTests(unittest.TestCase):
    @requires_client
    def test_checklist_is_ungated_with_optional_email_only(self):
        card = (CLIENT_ROOT / "components" / "LeadMagnetCard.tsx").read_text(encoding="utf-8")
        self.assertIn("No email required", card)
        self.assertIn("Optional: send me new guides", card)
        self.assertIn("Download the checklist (PDF)", card)
        self.assertIn("/lead-magnet/reviewer-baseline-checklist.pdf", card)
        # The download must be outside the optional-email state branch.
        self.assertLess(card.index("Download the checklist (PDF)"), card.index("state === 'done'"))
        self.assertTrue((CLIENT_ROOT / "public" / "lead-magnet" / "reviewer-baseline-checklist.pdf").exists())

    @requires_client
    def test_library_has_the_required_free_guides_and_no_email_gate(self):
        library = (CLIENT_ROOT / "lib" / "library.ts").read_text(encoding="utf-8")
        required = [
            "reviewers-baseline-checklist",
            "how-to-review-a-baseline-pack",
            "what-your-lender-or-verifier-will-ask-next",
            "what-a-baseline-can-and-cannot-prove",
            "how-to-read-a-land-cover-change-table",
            "why-rainfall-numbers-changed",
            "field-data-that-strengthens-a-baseline",
            "how-to-choose-a-geospatial-evidence-vendor",
            "after-acceptance-keeping-evidence-answerable",
        ]
        for slug in required:
            self.assertIn(f"slug: '{slug}'", library)
        self.assertIn("What this means for your reviewer", (CLIENT_ROOT / "app" / "library" / "[slug]" / "page.tsx").read_text(encoding="utf-8"))
        hub = (CLIENT_ROOT / "app" / "library" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("Free and ungated", hub)
        self.assertIn("Reviewer", hub)
        self.assertIn("Metadata", (CLIENT_ROOT / "app" / "library" / "[slug]" / "page.tsx").read_text(encoding="utf-8"))
        self.assertIn("Article", (CLIENT_ROOT / "app" / "library" / "[slug]" / "page.tsx").read_text(encoding="utf-8"))
        self.assertIn("BreadcrumbList", (CLIENT_ROOT / "lib" / "seo.ts").read_text(encoding="utf-8"))

    @requires_client
    def test_landing_removes_sales_forward_lines_and_adds_teaching_blocks(self):
        page = (CLIENT_ROOT / "app" / "page.tsx").read_text(encoding="utf-8")
        for removed in (
            "The pack is the promise.",
            "Start with one pack.",
            "Three landscapes. <span className=\"mark\">Download the actual files.",
        ):
            self.assertNotIn(removed, page)
        self.assertIn("UncomfortableQuestions", page)
        self.assertIn("NotForBlock", page)
        self.assertIn("Take a real reading", page)
        self.assertIn("The pack is the first question", page)
        self.assertIn("What your reviewer will ask", page)
        self.assertIn("/library", page)
        self.assertIn("1,003 mm", page)
        self.assertIn("905 mm", page)
        self.assertIn("2,208 mm", page)
        self.assertIn("8,076 km", page)
        not_for = (CLIENT_ROOT / "components" / "NotForBlock.tsx").read_text(encoding="utf-8")
        self.assertIn("Who this is not for", not_for)
        for line in ("certification", "carbon, biodiversity or soil quantification", "generic map or weather-catalog viewer"):
            self.assertIn(line, not_for)
        uncomfortable = (CLIENT_ROOT / "components" / "UncomfortableQuestions.tsx").read_text(encoding="utf-8")
        for line in (
            "A 20–28 km weather grid cannot tell you the rainfall on your 500-hectare reserve.",
            "A baseline pack does not prove impact, additionality or carbon/biodiversity value.",
            "We are not a VVB, a certification body or a legal opinion.",
            "A confidence grade is not a probability of approval.",
            "We can only read what your boundary, window and field data let us see.",
        ):
            self.assertIn(line, uncomfortable)

    @requires_client
    def test_pitch_and_docs_carry_the_same_worldview_and_qualification(self):
        pitch = (CLIENT_ROOT / "app" / "pitch" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("NotForBlock", pitch)
        self.assertIn("UncomfortableQuestions", pitch)
        self.assertIn("pageMetadata", pitch)
        self.assertIn("faqJsonLd", pitch)
        pitch_doc = (REPO_ROOT / "docs" / "PITCH_IN_ABSENCE.md").read_text(encoding="utf-8")
        sales = (REPO_ROOT / "docs" / "SALES_PACK.md").read_text(encoding="utf-8")
        for doc in (pitch_doc, sales):
            self.assertIn("Who this is not for", doc)
            self.assertIn("The uncomfortable questions", doc)

    @requires_client
    def test_draft_reading_is_distinct_from_the_paid_baseline_pack(self):
        preview = (CLIENT_ROOT / "components" / "StudioPackPreview.tsx").read_text(encoding="utf-8")
        self.assertIn("DRAFT READING — not a reviewed Baseline Pack", preview)
        self.assertIn("status: 'draft'", preview)
        self.assertIn("Draft exports", preview)
        self.assertIn("human-checked", preview)
        reading = (CLIENT_ROOT / "components" / "StudioReading.tsx").read_text(encoding="utf-8")
        self.assertIn("clearly marked DRAFT reading", reading)
        self.assertIn("Land-cover history", reading)
        self.assertIn("CHIRPS v3.0", reading)
        self.assertIn("How to read this reading", reading)
        self.assertIn("What your reviewer may ask next", reading)
        self.assertIn("confidenceRows.find((row) => row.label === 'Land-cover history')", reading)
        report = (REPO_ROOT / "report.py").read_text(encoding="utf-8")
        self.assertIn("DRAFT READING — not a reviewed Baseline Pack", report)
        self.assertIn("Sources & licences", report)
        manifest = (CLIENT_ROOT / "lib" / "manifest.ts").read_text(encoding="utf-8")
        self.assertIn("status: input.status ?? 'draft'", manifest)
        self.assertIn("area_definition", manifest)

    @requires_client
    def test_reviewer_and_workspace_trust_fixes(self):
        reviewer = (CLIENT_ROOT / "app" / "d" / "[id]" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("Not in this reading", reviewer)
        self.assertIn("Polygon area", reviewer)
        self.assertIn("geometryAreaKm2", reviewer)
        self.assertIn("status: 'final'", reviewer)
        workspace = (CLIENT_ROOT / "app" / "workspace" / "page.tsx").read_text(encoding="utf-8")
        self.assertNotIn("window.confirm", workspace)
        self.assertIn('role="dialog"', workspace)
        self.assertIn("Math.round(area * 100) / 100", workspace)
        self.assertIn("last_checked_at", workspace)
        self.assertIn("/pricing", workspace)
        self.assertIn("isRead(row) ? 'read' : 'draft'", workspace)
        map_component = (CLIENT_ROOT / "components" / "MapComponent.tsx").read_text(encoding="utf-8")
        self.assertIn("setMaxParallelImageRequests", map_component)
        self.assertIn("status !== 429", map_component)
        self.assertIn("window.setTimeout(() => addRasters(map, tileLayers), 260)", map_component)
        manifest = (CLIENT_ROOT / "lib" / "manifest.ts").read_text(encoding="utf-8")
        self.assertIn("area_km2", manifest)
        self.assertIn("preliminary_months", manifest)
        self.assertIn("attribution", manifest)


class SeoAndDiscoverabilityTests(unittest.TestCase):
    @requires_client
    def test_metadata_base_canonical_and_og_on_public_pages(self):
        layout = (CLIENT_ROOT / "app" / "layout.tsx").read_text(encoding="utf-8")
        self.assertIn("metadataBase: new URL(SITE_URL)", layout)
        self.assertIn("ORGANIZATION_JSON_LD", layout)
        self.assertIn("WEBSITE_JSON_LD", layout)
        self.assertIn("SOFTWARE_APPLICATION_JSON_LD", layout)
        seo = (CLIENT_ROOT / "lib" / "seo.ts").read_text(encoding="utf-8")
        for needle in ("https://geocontextualize.tech", "alternates: { canonical }", "openGraph", "twitter", "FAQPage", "BreadcrumbList", "WebApplication", "BusinessApplication"):
            self.assertIn(needle, seo)
        for rel in ("page.tsx", "sample/page.tsx", "pricing/page.tsx", "pitch/page.tsx", "about/page.tsx", "contact/page.tsx", "privacy/page.tsx", "terms/page.tsx", "faq/page.tsx", "glossary/page.tsx", "methodology/page.tsx", "sources/page.tsx", "library/page.tsx"):
            text = (CLIENT_ROOT / "app" / rel).read_text(encoding="utf-8")
            self.assertIn("pageMetadata", text, f"{rel} must define unique metadata")
        guide = (CLIENT_ROOT / "app" / "library" / "[slug]" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("generateMetadata", guide)
        self.assertIn("generateStaticParams", guide)

    @requires_client
    def test_private_routes_are_noindexed_and_public_routes_are_not(self):
        for rel in ("app/layout.tsx", "workspace/layout.tsx", "d/[id]/layout.tsx"):
            text = (CLIENT_ROOT / "app" / rel).read_text(encoding="utf-8")
            self.assertIn("index: false, follow: false", text, rel)
        config = (CLIENT_ROOT / "next.config.ts").read_text(encoding="utf-8")
        self.assertIn('value: "noindex, nofollow"', config)
        for route in ('"/app"', '"/workspace"', '"/d/:path*"'):
            self.assertIn(route, config)
        robots = (CLIENT_ROOT / "app" / "robots.ts").read_text(encoding="utf-8")
        for crawler in ("Googlebot", "Bingbot", "OAI-SearchBot", "GPTBot", "ClaudeBot", "PerplexityBot", "Applebot"):
            self.assertIn(crawler, robots)
        for disallowed in ("'/app'", "'/workspace'", "'/d/'", "'/api/'"):
            self.assertIn(disallowed, robots)
        self.assertIn("sitemap", robots)

    @requires_client
    def test_sitemap_lists_public_pages_and_excludes_utility_routes(self):
        sitemap = (CLIENT_ROOT / "app" / "sitemap.ts").read_text(encoding="utf-8")
        for route in ("'/'", "'/sample'", "'/pricing'", "'/pitch'", "'/library'", "'/about'", "'/contact'", "'/privacy'", "'/terms'"):
            self.assertIn(route, sitemap)
        self.assertIn("GUIDES.map", sitemap)
        for excluded in ("'/app'", "'/workspace'", "'/d/'", "'/api/'"):
            self.assertNotIn(excluded, sitemap)

    @requires_client
    def test_og_image_route_generates_1200x630_and_llms_files_exist(self):
        og = (CLIENT_ROOT / "app" / "og" / "route.tsx").read_text(encoding="utf-8")
        self.assertIn("ImageResponse", og)
        self.assertIn("width: 1200, height: 630", og)
        self.assertIn("GEOCONTEXTUALIZE".lower() if False else "GeoContextualize", og)
        llms = (CLIENT_ROOT / "public" / "llms.txt").read_text(encoding="utf-8")
        for needle in ("# GeoContextualize", "Who it is for", "What it is not", "Baseline Pack", "$2,500", "CHIRPS v3.0", "10.15780/G2JQ0P", "https://geocontextualize.tech/library", "Preferred citation"):
            self.assertIn(needle, llms)
        self.assertTrue((CLIENT_ROOT / "public" / "llms-full.txt").exists())

    @requires_client
    def test_structured_data_prices_match_the_pricing_page(self):
        seo = (CLIENT_ROOT / "lib" / "seo.ts").read_text(encoding="utf-8")
        pricing = (CLIENT_ROOT / "app" / "pricing" / "page.tsx").read_text(encoding="utf-8")
        for price in ("2500", "500", "5000", "1500", "15000"):
            self.assertIn(f"price: '{price}'", seo)
        for plan in ("Baseline Pack", "Evidence Room Starter", "Evidence Room Professional", "Evidence Room Enterprise"):
            self.assertIn(plan, seo)
        for price_text in ("$2,500", "monthly: 500", "annual: 5000", "monthly: 1500", "annual: 15000", "Custom"):
            self.assertIn(price_text, pricing)
        self.assertIn("PLAN_OFFERS_JSON_LD", pricing)
        self.assertIn("faqJsonLd(FAQS)", pricing)

    @requires_client
    def test_entity_pages_and_server_rendered_content_exist(self):
        about = (CLIENT_ROOT / "app" / "about" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("What GeoContextualize is", about) if "What GeoContextualize is" in about else self.assertIn("GeoContextualize is a web product", about)
        self.assertIn("DescribeyourArea", about)
        self.assertIn("contact form", about)
        glossary = (CLIENT_ROOT / "lib" / "library.ts").read_text(encoding="utf-8")
        for term in ("Reviewer-ready baseline pack", "Evidence Room", "Evidence manifest", "Confidence grade", "Baseline window", "Land-cover change", "Reference period", "Final vs preliminary", "Field observation", "What it is not"):
            self.assertIn(term, glossary)
        faq_page = (CLIENT_ROOT / "app" / "faq" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("faqJsonLd", faq_page)
        sample = (CLIENT_ROOT / "app" / "sample" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("The three readings at a glance", sample)
        self.assertIn("Rainfall provenance in these readings", sample)
        self.assertIn("CHIRPS v3.0", sample)
        self.assertIn("SAMPLES.map", sample)
        self.assertIn("Sources &amp; licences", sample)
        sources = (CLIENT_ROOT / "app" / "sources" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("UCSB Climate Hazards Center CHIRPS version 3.0 data processed by dynamical.org", sources)
        self.assertIn("No endorsement", sources)
        self.assertIn("CC-BY-4.0", sources)
        methodology = (CLIENT_ROOT / "app" / "methodology" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("true polygon geodesic area", methodology)
        self.assertIn("1991–2020", methodology)
        self.assertIn("60°N–60°S", methodology)
        self.assertIn("DRAFT reading versus the paid Baseline Pack", methodology)
        footer = (CLIENT_ROOT / "components" / "SiteFooter.tsx").read_text(encoding="utf-8")
        self.assertIn("'/library'", footer)
        self.assertIn("'/sources'", footer)
        self.assertIn("'/glossary'", footer)

