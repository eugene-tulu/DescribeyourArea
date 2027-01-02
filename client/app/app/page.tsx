'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import type { FeatureCollection, GeoJsonObject, Geometry } from 'geojson';
import {
  AlertTriangle, ArrowRight, ArrowUpRight, Check, FileUp, Globe, Layers, Loader2,
  MapPin, Search,
} from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import MapLegend, { type LegendClass } from '@/components/MapLegend';
import { StudioReading } from '@/components/StudioReading';
import { StudioPackPreview } from '@/components/StudioPackPreview';
import { computeStartDate } from '@/lib/window';
import { DEM_FALLBACK, NDVI_FALLBACK, numericRange, rangeQuery } from '@/lib/mapScales';
import { enrichObservations, type EnrichedObservation, type Observation } from '@/lib/observations';
import { BASEMAPS, type BasemapId } from '@/lib/basemaps';
import {
  bboxAreaKm2, effectiveAreaKm2, formatArea, formatNumber, geojsonBbox, geometryAreaKm2, isOk, normalizeSummary,
  landcoverLegend, readApiJson, type BoundingBox, type ClimateVegSeries, type JobState,
  type OfflineOffer, type RainProduct, type RainfallResult, type Summary, type ThematicLayer,
  type WorkPlan,
} from '@/lib/studio';

const MapComponent = dynamic(() => import('@/components/MapComponent'), {
  ssr: false,
  loading: () => (
    <div className="flex h-[440px] items-center justify-center bg-surface sm:h-[540px] xl:h-[620px]">
      <div className="flex items-center gap-2.5">
        <Globe className="h-5 w-5 animate-spin text-signal" />
        <span className="label">Loading map</span>
      </div>
    </div>
  ),
});

interface PlaceResult {
  place_id: number;
  display_name: string;
  lat: string;
  lon: string;
  boundingbox: [string, string, string, string];
  geojson?: GeoJsonObject;
}

const LOOKBACKS = [1, 3, 5, 10] as const;
const DATASETS = ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'] as const;
const LOOKBACK_LABEL = 'Lookback';

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function todayISO(): string {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')}`;
}

function shortPlace(name: string): string {
  return name.split(',').slice(0, 2).map((part) => part.trim()).filter(Boolean).join(', ');
}

function rectangleOf(bbox: BoundingBox): GeoJsonObject {
  return {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [[
        [bbox.west, bbox.south],
        [bbox.east, bbox.south],
        [bbox.east, bbox.north],
        [bbox.west, bbox.north],
        [bbox.west, bbox.south],
      ]],
    },
    properties: {},
  } as GeoJsonObject;
}

function mergeSummaries(previous: Summary | null, next: Summary | null): Summary | null {
  if (!next) return previous;
  if (!previous) return next;
  const merged: Summary = { ...previous };
  for (const key of ['dem', 'landcover', 'landcover_history', 'ndvi', 'rainfall'] as const) {
    if (next[key]) {
      (merged as Record<string, unknown>)[key] = next[key];
    }
  }
  merged.analysis = {
    ...previous.analysis,
    ...next.analysis,
    bbox_area_km2: previous.analysis?.bbox_area_km2 ?? next.analysis?.bbox_area_km2,
    datasets: Array.from(new Set([
      ...((previous.analysis?.datasets as string[] | undefined) ?? []),
      ...((next.analysis?.datasets as string[] | undefined) ?? []),
    ])),
  };
  merged.caveats = Array.from(new Set([...(previous.caveats ?? []), ...(next.caveats ?? [])]));
  return merged;
}

const STEP_LABELS = [
  ['01', 'Boundary'],
  ['02', 'Read'],
  ['03', 'Pack'],
] as const;

export default function StudioPage() {
  const backendUrl = useMemo(() => (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, ''), []);

  const [boundingBox, setBoundingBox] = useState<BoundingBox | null>(null);
  const [drawnFeatures, setDrawnFeatures] = useState<FeatureCollection<Geometry> | null>(null);
  const [uploadedGeojson, setUploadedGeojson] = useState<GeoJsonObject | null>(null);
  const [boundaryLabel, setBoundaryLabel] = useState('');
  const [areaKm2, setAreaKm2] = useState<number | null>(null);
  const [viewBounds, setViewBounds] = useState<[[number, number], [number, number]] | null>(null);
  const [mapKey, setMapKey] = useState(0);

  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState<PlaceResult[]>([]);
  const [searchBusy, setSearchBusy] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [uploadBusy, setUploadBusy] = useState(false);

  const [today, setToday] = useState('');
  const [endDate, setEndDate] = useState('');
  const [lookbackYears, setLookbackYears] = useState<number>(5);
  const [customStart, setCustomStart] = useState('');
  const [rainProduct, setRainProduct] = useState<RainProduct>('chirps');

  const [phase, setPhase] = useState<'idle' | 'reading' | 'success' | 'error'>('idle');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [readingMode, setReadingMode] = useState<'sync' | 'offline' | null>(null);
  const [activeCacheKey, setActiveCacheKey] = useState<string | null>(null);
  const [vegetation, setVegetation] = useState<ClimateVegSeries | null>(null);
  const [offline, setOffline] = useState<OfflineOffer | null>(null);
  const [jobStates, setJobStates] = useState<Record<string, JobState>>({});

  const [fieldObservations, setFieldObservations] = useState<Observation[]>([]);
  const [fieldFileName, setFieldFileName] = useState<string | null>(null);
  const [fieldRows, setFieldRows] = useState<EnrichedObservation[]>([]);

  const [activeLayer, setActiveLayer] = useState<ThematicLayer>('landcover');
  const [overlayVisible, setOverlayVisible] = useState(true);
  const [basemap, setBasemap] = useState<BasemapId>('hybrid');
  const [previewOpen, setPreviewOpen] = useState(false);
  const [workspaceProjectId, setWorkspaceProjectId] = useState<string | null>(null);
  const [resolvingWorkspace, setResolvingWorkspace] = useState(false);
  const [forgetState, setForgetState] = useState<'idle' | 'working' | 'done' | 'error'>('idle');

  const autoSeriesRef = useRef<Set<string>>(new Set());
  const workspaceAttachRef = useRef('');
  const autoReadRef = useRef(false);
  const autoQueueRef = useRef(false);
  const restoredReadingRef = useRef(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const iso = todayISO();
    setToday(iso);
    let initialEnd = iso;
    let initialStart = '';
    const params = new URLSearchParams(window.location.search);
    const projectId = params.get('workspace_project');
    if (projectId) setWorkspaceProjectId(projectId);
    const paramName = params.get('name');
    if (paramName) setBoundaryLabel(paramName);
    const ws = params.get('window_start') || '';
    const we = params.get('window_end') || '';
    if (/^\d{4}-\d{2}-\d{2}$/.test(we) && we <= iso) initialEnd = we;
    if (/^\d{4}-\d{2}-\d{2}$/.test(ws) && ws <= initialEnd) initialStart = ws;
    setEndDate(initialEnd);
    if (initialStart) setCustomStart(initialStart);
    const productParam = params.get('product');
    if (productParam === 'chirps' || productParam === 'rainfall') setRainProduct(productParam);
    const areaParam = params.get('area');
    let hadArea = false;
    if (areaParam) {
      try {
        const parsed = JSON.parse(areaParam) as { geometry?: GeoJsonObject } & GeoJsonObject;
        const geometryObj = (parsed?.geometry ?? parsed) as GeoJsonObject;
        setUploadedGeojson(geometryObj);
        const box = geojsonBbox(geometryObj);
        if (box) {
          setViewBounds([[box[0], box[1]], [box[2], box[3]]]);
          setAreaKm2(geometryAreaKm2(geometryObj) ?? bboxAreaKm2(box));
        }
        if (!paramName) setBoundaryLabel('Evidence Room site');
        hadArea = true;
      } catch {
        /* a malformed shared area falls back to the empty studio */
      }
    }
    if (!projectId) return;
    // A saved site is restored by id, not by embedding its boundary in the URL:
    // the authenticated workspace record holds the geometry, window, product and
    // saved reading, so a large outline never appears in the address bar.
    setResolvingWorkspace(true);
    let cancelled = false;
    (async () => {
      try {
        const response = await fetch(`${backendUrl}/v1/workspace/projects/${projectId}`, { credentials: 'include' });
        if (!response.ok) {
          throw new Error(response.status === 401
            ? 'Sign in to open this saved site from the Evidence Room.'
            : 'Could not load this saved site.');
        }
        const body = await response.json() as {
          project?: {
            name?: string; geojson?: GeoJsonObject;
            window_start?: string | null; window_end?: string | null;
            product?: string | null; cache_key?: string | null;
            last_summary?: Summary | null;
          };
        };
        const project = body.project;
        if (!project) throw new Error('Could not load this saved site.');
        if (cancelled) return;
        if (project.geojson) {
          setUploadedGeojson(project.geojson);
          const box = geojsonBbox(project.geojson);
          if (box) setViewBounds([[box[0], box[1]], [box[2], box[3]]]);
        }
        if (project.name) setBoundaryLabel(project.name);
        const savedSummary = project.last_summary ?? null;
        const savedProduct = (project.product || savedSummary?.rainfall?.product || productParam || 'chirps') as RainProduct;
        if (savedProduct === 'chirps' || savedProduct === 'rainfall') setRainProduct(savedProduct);
        const savedStart = (project.window_start || '').slice(0, 10);
        const savedEnd = (project.window_end || '').slice(0, 10);
        if (/^\d{4}-\d{2}-\d{2}$/.test(savedEnd) && savedEnd <= iso) {
          setEndDate(savedEnd);
          if (/^\d{4}-\d{2}-\d{2}$/.test(savedStart) && savedStart <= savedEnd) setCustomStart(savedStart);
        } else if (/^\d{4}-\d{2}-\d{2}$/.test(savedStart) && savedStart <= initialEnd) {
          setCustomStart(savedStart);
        }
        const polygonArea = geometryAreaKm2(project.geojson)
          ?? (typeof savedSummary?.analysis?.area_km2 === 'number' ? savedSummary.analysis.area_km2 : null);
        if (polygonArea != null) setAreaKm2(polygonArea);
        if (savedSummary && Object.keys(savedSummary).length > 0) {
          const normalized = normalizeSummary(savedSummary);
          restoredReadingRef.current = true;
          setSummary(normalized);
          setPhase('success');
          setReadingMode('offline');
          const key = project.cache_key ?? normalized.analysis?.area_key ?? normalized.rainfall?.cache_key ?? null;
          setActiveCacheKey(key);
          const savedVeg = (savedSummary as { vegetation_series?: ClimateVegSeries }).vegetation_series;
          if (savedVeg && Array.isArray(savedVeg.series) && savedVeg.series.length) setVegetation(savedVeg);
          // The saved reading is already attached: do not re-attach it on open.
          workspaceAttachRef.current = `${projectId}:${key ?? ''}:0::0:`;
        } else {
          autoReadRef.current = true;
        }
      } catch (caught) {
        if (cancelled) return;
        if (!hadArea) {
          setError(caught instanceof Error ? caught.message : 'Could not load this saved site.');
          setPhase('error');
        } else {
          autoReadRef.current = true;
        }
      } finally {
        if (!cancelled) setResolvingWorkspace(false);
      }
    })();
    return () => { cancelled = true; };
  }, [backendUrl]);

  const startDate = endDate ? (customStart || computeStartDate(endDate, lookbackYears, 'years')) : '';
  const windowValid = Boolean(startDate && endDate && today && endDate <= today && startDate <= endDate);

  const currentGeojson = useCallback((): GeoJsonObject | null => {
    if (uploadedGeojson) return uploadedGeojson;
    if (drawnFeatures?.features.length) return drawnFeatures;
    if (boundingBox) return rectangleOf(boundingBox);
    return null;
  }, [uploadedGeojson, drawnFeatures, boundingBox]);

  const aoiGeojson = useMemo(() => currentGeojson(), [currentGeojson]);
  const hasBoundary = Boolean(aoiGeojson);

  const liveSummary = useMemo(() => (summary ? normalizeSummary(summary) : null), [summary]);
  const location = boundaryLabel || (liveSummary ? [liveSummary.admin?.country ?? liveSummary.country, liveSummary.admin?.admin1, liveSummary.admin?.admin2].filter(Boolean).join(' · ') : '');

  const clearReading = useCallback(() => {
    setSummary(null);
    setPhase('idle');
    setError(null);
    setLoading(false);
    setOffline(null);
    setJobStates({});
    setActiveCacheKey(null);
    setReadingMode(null);
    setVegetation(null);
    setFieldObservations([]);
    setFieldFileName(null);
    setFieldRows([]);
    setActiveLayer('landcover');
    setOverlayVisible(true);
    autoSeriesRef.current = new Set();
    restoredReadingRef.current = false;
  }, []);

  const clearBoundary = useCallback(() => {
    setBoundingBox(null);
    setDrawnFeatures(null);
    setUploadedGeojson(null);
    setBoundaryLabel('');
    setAreaKm2(null);
    setViewBounds(null);
    setSearchQuery('');
    setSearchResults([]);
    setSearchError(null);
    setMapKey((value) => value + 1);
    clearReading();
    setWorkspaceProjectId(null);
  }, [clearReading]);

  const adoptGeojson = useCallback((geojson: GeoJsonObject, label: string, source: 'search' | 'upload' | 'draw') => {
    const bbox = geojsonBbox(geojson);
    setUploadedGeojson(source === 'draw' ? null : geojson);
    setDrawnFeatures(source === 'draw' ? null : null);
    setBoundingBox(null);
    if (source === 'draw') {
      setDrawnFeatures(geojson.type === 'FeatureCollection' ? geojson as FeatureCollection<Geometry> : { type: 'FeatureCollection', features: [{ type: 'Feature', geometry: geojson as Geometry, properties: {} }] });
    }
    setBoundaryLabel(label);
    setAreaKm2(geometryAreaKm2(geojson) ?? bboxAreaKm2(bbox));
    if (bbox) setViewBounds([[bbox[0], bbox[1]], [bbox[2], bbox[3]]]);
    setSearchResults([]);
    setSearchError(null);
    clearReading();
  }, [clearReading]);

  const handleBoundingBoxCreated = useCallback((bbox: BoundingBox | null) => {
    setBoundingBox(bbox);
    if (bbox) {
      const rectangle = rectangleOf(bbox);
      setAreaKm2(geometryAreaKm2(rectangle) ?? bboxAreaKm2([bbox.west, bbox.south, bbox.east, bbox.north]));
      setBoundaryLabel('Drawn boundary');
    } else if (!uploadedGeojson && !drawnFeatures?.features.length) {
      setBoundaryLabel('');
      setAreaKm2(null);
    }
    clearReading();
  }, [clearReading, uploadedGeojson, drawnFeatures]);

  const handleFeaturesChange = useCallback((geojson: FeatureCollection) => {
    if (!geojson.features.length) return;
    setUploadedGeojson(null);
    setBoundingBox(null);
    setDrawnFeatures(geojson);
    setBoundaryLabel('Drawn boundary');
    setAreaKm2(geometryAreaKm2(geojson) ?? bboxAreaKm2(geojsonBbox(geojson)));
    clearReading();
  }, [clearReading]);

  async function canonicalize(geojson: GeoJsonObject): Promise<GeoJsonObject> {
    const response = await fetch(`${backendUrl}/areas/canonicalize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ geojson }),
    });
    const body = await readApiJson<{ detail?: string; geometry?: GeoJsonObject }>(response);
    if (!response.ok) throw new Error(body.detail || 'That boundary could not be read as WGS84.');
    return (body.geometry ?? (body as unknown as GeoJsonObject));
  }

  async function runSearch() {
    const query = searchQuery.trim();
    if (query.length < 3) return;
    setSearchBusy(true);
    setSearchError(null);
    try {
      const response = await fetch(
        `https://nominatim.openstreetmap.org/search?format=json&q=${encodeURIComponent(query)}&limit=5&addressdetails=1&polygon_geojson=1`,
        { headers: { Accept: 'application/json' } },
      );
      if (!response.ok) throw new Error('Place search is unavailable right now.');
      const data = await response.json();
      const results = Array.isArray(data) ? data as PlaceResult[] : [];
      setSearchResults(results);
      if (!results.length) setSearchError('No place matched. Try a district, conservancy or coordinate pair; or draw on the map.');
    } catch (caught) {
      setSearchError(caught instanceof Error ? caught.message : 'Place search is unavailable. Draw on the map or upload a GeoJSON.');
      setSearchResults([]);
    } finally {
      setSearchBusy(false);
    }
  }

  async function choosePlace(result: PlaceResult) {
    setSearchBusy(true);
    setSearchError(null);
    try {
      const [south, north, west, east] = result.boundingbox.map(Number);
      let geojson: GeoJsonObject;
      if (result.geojson && (result.geojson.type === 'Polygon' || result.geojson.type === 'MultiPolygon')) {
        geojson = result.geojson;
      } else if ([south, north, west, east].every(Number.isFinite)) {
        geojson = rectangleOf({ north, south, east, west });
      } else {
        const lat = Number(result.lat); const lon = Number(result.lon);
        geojson = rectangleOf({ north: lat + 0.08, south: lat - 0.08, east: lon + 0.08, west: lon - 0.08 });
      }
      const canonical = await canonicalize(geojson);
      adoptGeojson(canonical, shortPlace(result.display_name), 'search');
      setSearchQuery(shortPlace(result.display_name));
      setViewBounds(() => {
        const box = geojsonBbox(canonical);
        return box ? [[box[0], box[1]], [box[2], box[3]]] : null;
      });
    } catch (caught) {
      setSearchError(caught instanceof Error ? caught.message : 'That place could not be turned into a boundary.');
    } finally {
      setSearchBusy(false);
    }
  }

  async function handleUpload(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploadBusy(true);
    setSearchError(null);
    try {
      if (/\.(geojson|json)$/i.test(file.name)) {
        if (file.size > 500_000) throw new Error('GeoJSON uploads are limited to 500 KB. Simplify the geometry and try again.');
        const text = await file.text();
        const parsed = JSON.parse(text) as GeoJsonObject;
        if (!parsed || typeof parsed !== 'object' || !('type' in parsed)) throw new Error('That file is not a GeoJSON object.');
        const canonical = await canonicalize(parsed);
        adoptGeojson(canonical, file.name.replace(/\.(geojson|json)$/i, ''), 'upload');
      } else {
        if (file.size > 16 * 1024 * 1024) throw new Error('Boundary files are limited to 16 MB.');
        const form = new FormData();
        form.append('file', file);
        const response = await fetch(`${backendUrl}/v1/boundary/convert`, { method: 'POST', body: form });
        const body = await readApiJson<{ detail?: string; geojson?: GeoJsonObject }>(response);
        if (!response.ok) throw new Error(body.detail || 'That boundary file could not be read.');
        if (!body.geojson) throw new Error('That boundary file contained no polygon.');
        adoptGeojson(body.geojson, file.name.replace(/\.[^.]+$/, ''), 'upload');
      }
    } catch (caught) {
      setSearchError(caught instanceof Error ? caught.message : 'That boundary file could not be read.');
    } finally {
      setUploadBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }

  function changeWindow(nextEnd: string, nextLookback: number, nextCustomStart = '') {
    setEndDate(nextEnd);
    setLookbackYears(nextLookback);
    setCustomStart(nextCustomStart);
    if (summary || offline) clearReading();
  }

  function changeRainProduct(product: RainProduct) {
    if (product === rainProduct) return;
    setRainProduct(product);
    if (summary || offline) clearReading();
  }

  async function loadOfflineOffer(geojson: GeoJsonObject): Promise<OfflineOffer | null> {
    try {
      const params = new URLSearchParams({ window_start: startDate, window_end: endDate });
      const response = await fetch(`${backendUrl}/rainfall/plan?${params.toString()}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ geojson, indicator: DATASETS.join(','), product: rainProduct }),
      });
      if (!response.ok) return null;
      const body = await readApiJson<{
        plans?: WorkPlan[];
        analysis?: { area_km2?: number; bbox_area_km2?: number; synchronous_limit_km2?: number };
      }>(response);
      const offer: OfflineOffer = {
        areaKm2: body.analysis?.area_km2 ?? geometryAreaKm2(geojson) ?? areaKm2 ?? 0,
        bboxAreaKm2: body.analysis?.bbox_area_km2 ?? null,
        limitKm2: body.analysis?.synchronous_limit_km2 ?? 100,
        plans: body.plans ?? [],
        queued: [],
        refused: [],
      };
      setOffline(offer);
      return offer;
    } catch {
      /* the 413 error below explains the limit */
      return null;
    }
  }

  async function fetchContextArtefacts(key: string, indicators?: string): Promise<Summary | null> {
    const params = new URLSearchParams({
      cache_key: key,
      window_start: startDate,
      window_end: endDate,
      product: rainProduct,
    });
    if (indicators) params.set('indicators', indicators);
    const response = await fetch(`${backendUrl}/context?${params.toString()}`);
    if (!response.ok) return null;
    const body = await readApiJson<{ summary?: Summary }>(response);
    return body.summary ?? null;
  }

  async function fetchRainfallByKey(key: string): Promise<RainfallResult | null> {
    const params = new URLSearchParams({
      cache_key: key,
      indicator: rainProduct,
      window_start: startDate,
      window_end: endDate,
    });
    const response = await fetch(`${backendUrl}/rainfall?${params.toString()}`);
    if (!response.ok) return null;
    const body = await readApiJson<{ rainfall?: RainfallResult }>(response);
    return body.rainfall ?? null;
  }

  async function loadVegetationSeries(key: string) {
    const params = new URLSearchParams({
      cache_key: key,
      indicator: 'vegetation_series',
      window_start: startDate,
      window_end: endDate,
    });
    try {
      const response = await fetch(`${backendUrl}/rainfall?${params.toString()}`);
      if (!response.ok) return;
      const body = await readApiJson<{ rainfall?: ClimateVegSeries }>(response);
      if (body.rainfall) setVegetation(body.rainfall);
    } catch {
      /* the chart falls back to rainfall alone */
    }
  }

  async function pollRainfall(key: string) {
    const windowSig = `${key}:${startDate}:${endDate}:${rainProduct}`;
    if (autoSeriesRef.current.has(`poll-rain:${windowSig}`)) return;
    autoSeriesRef.current.add(`poll-rain:${windowSig}`);
    setJobStates((previous) => ({ ...previous, rainfall: previous.rainfall ?? 'pending' }));
    for (let attempt = 0; attempt < 120; attempt += 1) {
      try {
        const params = new URLSearchParams({
          cache_key: key,
          indicator: 'rainfall',
          product: rainProduct,
          window_start: startDate,
          window_end: endDate,
        });
        const response = await fetch(`${backendUrl}/rainfall/status?${params.toString()}`);
        if (response.ok) {
          const data = await readApiJson<{ submission?: { state?: string }; computed?: boolean }>(response);
          const state = String(data.submission?.state ?? (data.computed ? 'ready' : 'pending')) as JobState;
          if (data.computed || state === 'ready') {
            const rainfall = await fetchRainfallByKey(key);
            if (rainfall && isOk(rainfall)) {
              setSummary((previous) => (previous ? { ...previous, rainfall } : previous));
              setJobStates((previous) => ({ ...previous, rainfall: 'ready' }));
              return;
            }
          }
          setJobStates((previous) => ({ ...previous, rainfall: state }));
          if (state === 'failed' || state === 'rejected' || state === 'not_submitted') return;
        }
      } catch {
        /* transient poll failure; keep the wait honest */
      }
      await sleep(3000);
    }
  }

  async function submitAndPoll(key: string, indicator: string, onReady: () => Promise<void>) {
    const geojson = currentGeojson();
    if (!geojson) return;
    try {
      const params = new URLSearchParams({ window_start: startDate, window_end: endDate });
      const response = await fetch(`${backendUrl}/rainfall/submit?${params.toString()}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ geojson, indicator, product: rainProduct }),
      });
      const data = await readApiJson<{ detail?: string; cache_key?: string; submission?: { state?: string } }>(response);
      if (!response.ok) {
        setJobStates((previous) => ({ ...previous, [indicator]: 'failed' }));
        return;
      }
      const jobKey = data.cache_key ?? key;
      let state = (data.submission?.state ?? 'pending') as JobState;
      setJobStates((previous) => ({ ...previous, [indicator]: state }));
      if (state === 'ready') {
        setJobStates((previous) => ({ ...previous, [indicator]: 'ready' }));
        await onReady();
        return;
      }
      for (let attempt = 0; attempt < 240; attempt += 1) {
        await sleep(3000);
        try {
          const pollParams = new URLSearchParams({
            cache_key: jobKey,
            indicator,
            product: rainProduct,
            window_start: startDate,
            window_end: endDate,
          });
          const pollResponse = await fetch(`${backendUrl}/rainfall/status?${pollParams.toString()}`);
          if (!pollResponse.ok) continue;
          const pollData = await readApiJson<{ submission?: { state?: string }; computed?: boolean }>(pollResponse);
          state = String(pollData.submission?.state ?? (pollData.computed ? 'ready' : 'pending')) as JobState;
          setJobStates((previous) => ({ ...previous, [indicator]: state }));
          if (state === 'ready') {
            await onReady();
            return;
          }
          if (state === 'failed' || state === 'rejected' || state === 'not_submitted') return;
        } catch {
          /* keep polling */
        }
      }
    } catch {
      setJobStates((previous) => ({ ...previous, [indicator]: 'failed' }));
    }
  }

  async function buildVegetationSeries() {
    const key = activeCacheKey ?? syncKey ?? summary?.analysis?.area_key ?? null;
    if (!key || loading) return;
    setJobStates((previous) => ({ ...previous, vegetation_series: 'pending' }));
    await submitAndPoll(key, 'vegetation_series', async () => {
      await loadVegetationSeries(key);
    });
  }

  async function handleRead() {
    if (!hasBoundary || !windowValid || loading) return;
    const geojson = currentGeojson();
    if (!geojson) return;
    restoredReadingRef.current = false;
    setLoading(true);
    setPhase('reading');
    setError(null);
    setSummary(null);
    setOffline(null);
    setJobStates({});
    setActiveCacheKey(null);
    setReadingMode(null);
    setVegetation(null);
    setFieldObservations([]);
    setFieldFileName(null);
    setFieldRows([]);
    autoSeriesRef.current = new Set();

    try {
      const params = new URLSearchParams({
        include_ndvi: 'true',
        datasets: DATASETS.join(','),
        sensor: 'auto',
        window_start: startDate,
        window_end: endDate,
      });
      const response = await fetch(`${backendUrl}/generate-context?${params.toString()}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ geojson, product: rainProduct }),
      });
      if (!response.ok) {
        const failure = await readApiJson<{ detail?: string }>(response).catch(() => ({ detail: undefined }));
        const detail = String(failure.detail || '');
        if (response.status === 413 && detail.includes('synchronous limit')) {
          const offer = await loadOfflineOffer(geojson);
          if (offer && workspaceProjectId) autoQueueRef.current = true;
          setPhase('idle');
          setLoading(false);
          return;
        }
        throw new Error(detail || `The reading failed (${response.status}). Try a smaller boundary or try again.`);
      }
      const data = await readApiJson<{ summary?: Summary }>(response);
      const next = data.summary;
      if (!next) throw new Error('The server returned no reading for this boundary.');
      const area = effectiveAreaKm2(next, areaKm2);
      if (area != null) setAreaKm2(area);
      setSummary(next);
      setPhase('success');
      setReadingMode('sync');
      const key = next.rainfall?.cache_key ?? next.ndvi?.sync_key ?? next.analysis?.area_key ?? null;
      setActiveCacheKey(key);
      setActiveLayer('landcover');
      setOverlayVisible(true);
      if (next.rainfall && next.rainfall.status !== 'ok' && key) {
        void pollRainfall(key);
      }
      if (!location) {
        const label = [next.admin?.country ?? next.country, next.admin?.admin1, next.admin?.admin2].filter(Boolean).join(' · ');
        if (label) setBoundaryLabel(label);
      }
    } catch (caught) {
      const message = caught instanceof Error ? caught.message : 'The reading failed. Try again.';
      setError(message);
      setPhase('error');
    } finally {
      setLoading(false);
    }
  }

  async function queueOffline() {
    if (!offline || loading) return;
    const geojson = currentGeojson();
    if (!geojson) return;
    setLoading(true);
    setPhase('reading');
    setError(null);
    const indicators = offline.plans.map((plan) => plan.indicator).filter((value): value is string => Boolean(value));
    const queued: string[] = [];
    const refused: string[] = [];
    let key: string | null = null;
    try {
      for (const indicator of indicators) {
        const params = new URLSearchParams({ window_start: startDate, window_end: endDate });
        const response = await fetch(`${backendUrl}/rainfall/submit?${params.toString()}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ geojson, indicator, product: rainProduct }),
        }).catch(() => null);
        if (!response || !response.ok) {
          refused.push(indicator);
          setJobStates((previous) => ({ ...previous, [indicator]: 'failed' }));
          continue;
        }
        const data = await readApiJson<{ cache_key?: string; submission?: { state?: string } }>(response);
        key = data.cache_key ?? key;
        queued.push(indicator);
        setJobStates((previous) => ({ ...previous, [indicator]: (data.submission?.state ?? 'pending') as JobState }));
      }
      setOffline((previous) => (previous ? { ...previous, queued, refused } : previous));
      if (!key) throw new Error('The background read could not be queued. Try a smaller boundary or try again.');
      setActiveCacheKey(key);

      let reached = queued.length === 0 && refused.length > 0;
      for (let attempt = 0; attempt < 240; attempt += 1) {
        const states: Record<string, JobState> = {};
        let allDone = true;
        for (const indicator of queued) {
          try {
            const pollParams = new URLSearchParams({
              cache_key: key,
              indicator,
              product: rainProduct,
              window_start: startDate,
              window_end: endDate,
            });
            const pollResponse = await fetch(`${backendUrl}/rainfall/status?${pollParams.toString()}`);
            if (pollResponse.ok) {
              const pollData = await readApiJson<{ submission?: { state?: string }; computed?: boolean }>(pollResponse);
              const state = String(pollData.submission?.state ?? (pollData.computed ? 'ready' : 'pending')) as JobState;
              states[indicator] = state;
              if (!['ready', 'failed', 'rejected', 'not_submitted'].includes(state)) allDone = false;
            } else {
              allDone = false;
            }
          } catch {
            allDone = false;
          }
        }
        setJobStates((previous) => ({ ...previous, ...states }));
        if (allDone) {
          reached = Object.values(states).some((state) => state === 'ready');
          break;
        }
        await sleep(3000);
      }

      const context = await fetchContextArtefacts(key);
      if (!context) {
        throw new Error(reached
          ? 'The background read finished without a usable result. Try again or use a smaller boundary.'
          : 'The background read is still running. Re-open this area in a moment; the work continues on the server.');
      }
      const finalSummary: Summary = {
        ...context,
        analysis: {
          ...(context.analysis ?? {}),
          bbox_area_km2: areaKm2 ?? offline.areaKm2,
          bbox: geojsonBbox(geojson) ?? undefined,
          area_key: key,
        },
      };
      setSummary(finalSummary);
      setPhase('success');
      setReadingMode('offline');
      setOffline(null);
      setActiveLayer('landcover');
      setOverlayVisible(true);
      void loadVegetationSeries(key);
      if (!isOk(finalSummary.rainfall)) void pollRainfall(key);
    } catch (caught) {
      const message = caught instanceof Error ? caught.message : 'The background read failed. Try again.';
      setError(message);
      setPhase('error');
    } finally {
      setLoading(false);
    }
  }

  async function forgetArea() {
    const key = activeCacheKey ?? summary?.rainfall?.cache_key ?? summary?.analysis?.area_key ?? null;
    if (!key) return;
    setForgetState('working');
    try {
      const response = await fetch(`${backendUrl}/rainfall/forget`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cache_key: key }),
      });
      if (!response.ok) throw new Error('Could not remove that series. Try again.');
      setForgetState('done');
      clearReading();
    } catch {
      setForgetState('error');
    }
  }

  useEffect(() => {
    if (resolvingWorkspace) return;
    if (!autoReadRef.current) return;
    if (!hasBoundary || !windowValid || loading) return;
    if (phase === 'success' || phase === 'error') return;
    autoReadRef.current = false;
    void handleRead();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasBoundary, windowValid, loading, phase, startDate, endDate, customStart, lookbackYears, resolvingWorkspace]);

  useEffect(() => {
    if (!autoQueueRef.current || !offline || loading || phase !== 'idle') return;
    if (offline.queued.length > 0) return;
    autoQueueRef.current = false;
    void queueOffline();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [offline, loading, phase]);

  const syncKey = useMemo(() => {
    if (!summary) return null;
    const ndviKey = (summary.ndvi as { sync_key?: string } | null | undefined)?.sync_key;
    const rainKey = summary.rainfall?.cache_key;
    return ndviKey ?? rainKey ?? null;
  }, [summary]);

  useEffect(() => {
    if (phase !== 'success' || !summary) return;
    if (restoredReadingRef.current) return;
    const key = activeCacheKey ?? syncKey ?? summary.analysis?.area_key ?? null;
    if (!key) return;
    const windowSig = `${startDate}:${endDate}:${rainProduct}`;

    if (!isOk(summary.rainfall)) {
      const marker = `poll-rain:${key}:${windowSig}`;
      if (!autoSeriesRef.current.has(marker)) {
        autoSeriesRef.current.add(marker);
        void pollRainfall(key);
      }
      return;
    }

    const historyOk = summary.landcover_history?.status === 'ok';
    if (!historyOk) {
      const marker = `history:${key}:${windowSig}`;
      if (!autoSeriesRef.current.has(marker)) {
        autoSeriesRef.current.add(marker);
        void submitAndPoll(key, 'landcover_history', async () => {
          const context = await fetchContextArtefacts(key, 'landcover_history');
          if (context) setSummary((previous) => mergeSummaries(previous, context));
        });
      }
      return;
    }

    if ((vegetation?.series?.length ?? 0) === 0) {
      const marker = `veg:${key}:${windowSig}`;
      if (!autoSeriesRef.current.has(marker)) {
        autoSeriesRef.current.add(marker);
        void submitAndPoll(key, 'vegetation_series', async () => {
          await loadVegetationSeries(key);
        });
      }
    }
    // The helpers are intentionally read fresh against the current window and outline.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, summary, activeCacheKey, syncKey, vegetation, startDate, endDate, rainProduct]);

  useEffect(() => {
    if (fieldObservations.length === 0) {
      setFieldRows([]);
      return;
    }
    const fallback = enrichObservations(fieldObservations, summary);
    const demTiles = summary?.dem?.tiles ?? [];
    const landcoverTiles = summary?.landcover?.tiles ?? [];
    if (!summary || (demTiles.length === 0 && landcoverTiles.length === 0)) {
      setFieldRows(fallback);
      return;
    }
    const controller = new AbortController();
    fetch(`${backendUrl}/v1/enrich`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        observations: fieldObservations.map(({ id, lon, lat, timestamp }) => ({ id, lon, lat, timestamp })),
        dem_tiles: demTiles,
        landcover_tiles: landcoverTiles,
        ndvi_mean: summary.ndvi?.mean ?? null,
        ndvi_cache_key: activeCacheKey ?? undefined,
        ndvi_sync_key: activeCacheKey ? undefined : syncKey ?? undefined,
        landcover_dominant: typeof summary.landcover?.dominant_class === 'string' ? summary.landcover.dominant_class : null,
        rainfall_series: summary.rainfall?.series ?? [],
        bbox: summary.analysis?.bbox ?? null,
      }),
    })
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error('enrich failed'))))
      .then((data: { records?: Array<{ id?: string | null; ndvi?: number | null; landcover?: string | null; rainfall_mm?: number | null; elevation_m?: number | null; flags?: string[] }> }) => {
        const byId = new Map((data.records ?? []).map((record) => [record.id ?? '', record]));
        setFieldRows(fieldObservations.map((observation) => {
          const record = byId.get(observation.id);
          const local = fallback.find((row) => row.id === observation.id);
          return {
            ...observation,
            ndvi: record?.ndvi ?? local?.ndvi ?? null,
            landcover: record?.landcover ?? local?.landcover ?? null,
            rainfall_mm: record?.rainfall_mm ?? local?.rainfall_mm ?? null,
            elevation_m: record?.elevation_m ?? local?.elevation_m ?? null,
            flags: record?.flags ?? local?.flags ?? [],
          };
        }));
      })
      .catch(() => {
        if (!controller.signal.aborted) setFieldRows(fallback);
      });
    return () => controller.abort();
  }, [fieldObservations, summary, activeCacheKey, syncKey, backendUrl]);

  useEffect(() => {
    if (!workspaceProjectId || !liveSummary || phase !== 'success') return;
    const records = fieldRows.length ? fieldRows : fieldObservations;
    const recordsSignature = records.map((row) => {
      const item = row as { id?: string | null; ndvi?: number | null; flags?: string[] };
      return `${item.id ?? ''}:${item.ndvi ?? ''}:${(item.flags ?? []).join('|')}`;
    }).join(';');
    const vegetationSignature = (vegetation?.series ?? []).length;
    const signature = `${workspaceProjectId}:${activeCacheKey}:${records.length}:${fieldFileName}:${recordsSignature}:${vegetationSignature}`;
    if (workspaceAttachRef.current === signature) return;
    workspaceAttachRef.current = signature;
    void fetch(`${backendUrl}/v1/workspace/projects/${workspaceProjectId}/attach`, {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        summary: liveSummary,
        cache_key: activeCacheKey,
        product: rainProduct,
        records,
        field_file_name: fieldFileName,
        vegetation_series: vegetation,
      }),
    }).then((response) => {
      if (!response.ok) workspaceAttachRef.current = '';
    }).catch(() => { workspaceAttachRef.current = ''; });
  }, [workspaceProjectId, liveSummary, phase, activeCacheKey, fieldRows, fieldObservations, fieldFileName, rainProduct, vegetation, backendUrl]);

  const demStretch = useMemo(() => (summary?.dem ? numericRange(summary.dem, DEM_FALLBACK) : null), [summary?.dem]);
  const ndviStretch = useMemo(() => (summary?.ndvi ? numericRange(summary.ndvi, NDVI_FALLBACK, [-1, 1]) : null), [summary?.ndvi]);
  const ndviAvailable = Boolean(summary?.ndvi && isOk(summary.ndvi));
  const landcoverAvailable = Boolean(summary?.landcover && isOk(summary.landcover));
  const changeAvailable = Boolean(summary?.landcover_history?.change?.status === 'ok');

  useEffect(() => {
    if (activeLayer === 'ndvi' && !ndviAvailable) setActiveLayer('landcover');
    if (activeLayer === 'dem' && !summary?.dem) setActiveLayer('landcover');
    if (activeLayer === 'landcover_change' && !changeAvailable) setActiveLayer('landcover');
  }, [activeLayer, ndviAvailable, changeAvailable, summary?.dem]);

  const tileLayers = useMemo(() => {
    if (!summary || !overlayVisible) return undefined;
    const bbox = summary.analysis?.bbox;
    const useBboxRoute = readingMode === 'sync' && !!syncKey && Array.isArray(bbox) && bbox.length === 4;
    const canTile = !!activeCacheKey || useBboxRoute;
    if (!canTile) return undefined;
    const base = useBboxRoute ? `${backendUrl}/tiles/bbox` : `${backendUrl}/tiles/${activeCacheKey}`;
    const bboxQuery = useBboxRoute && bbox ? `bbox=${bbox.map((value) => value.toFixed(5)).join(',')}` : '';
    const areaKey = summary.analysis?.area_key;
    const geomQuery = useBboxRoute && aoiGeojson && !areaKey ? `geom=${encodeURIComponent(JSON.stringify(aoiGeojson))}` : '';
    const areaQuery = useBboxRoute ? (areaKey ? `area_key=${encodeURIComponent(areaKey)}` : geomQuery) : '';
    const tileUrl = (indicator: string, stretch?: [number, number] | null) => {
      const query: string[] = [];
      if (bboxQuery) query.push(bboxQuery);
      if (areaQuery) query.push(areaQuery);
      const range = rangeQuery(stretch);
      if (range) query.push(range);
      return `${base}/${indicator}/{z}/{x}/{y}.png${query.length ? `?${query.join('&')}` : ''}`;
    };
    const bounds = (Array.isArray(bbox) && bbox.length === 4 ? [bbox[0], bbox[1], bbox[2], bbox[3]] : aoiGeojson ? geojsonBbox(aoiGeojson) : null) as [number, number, number, number] | null;
    const layers: Array<{ id: string; url: string; attribution: string; opacity?: number; zIndex?: number; bounds?: [number, number, number, number] }> = [];
    if (activeLayer === 'dem' && summary.dem && isOk(summary.dem) && demStretch) {
      layers.push({ id: 'dem', url: tileUrl('dem', demStretch), attribution: 'Elevation', opacity: 0.82, zIndex: 400, bounds: bounds ?? undefined });
    } else if (activeLayer === 'landcover' && landcoverAvailable) {
      layers.push({ id: 'landcover', url: tileUrl('landcover'), attribution: 'Land cover', opacity: 0.86, zIndex: 410, bounds: bounds ?? undefined });
    } else if (activeLayer === 'ndvi' && ndviAvailable && ndviStretch) {
      if (useBboxRoute && syncKey) {
        layers.push({
          id: 'ndvi',
          url: `${backendUrl}/tiles/sync/${syncKey}/ndvi/{z}/{x}/{y}.png?${[areaQuery, rangeQuery(ndviStretch)].filter(Boolean).join('&')}`,
          attribution: 'NDVI',
          opacity: 0.86,
          zIndex: 420,
          bounds: bounds ?? undefined,
        });
      } else if (activeCacheKey) {
        layers.push({ id: 'ndvi', url: tileUrl('ndvi', ndviStretch), attribution: 'NDVI', opacity: 0.86, zIndex: 420, bounds: bounds ?? undefined });
      }
    } else if (activeLayer === 'landcover_change' && changeAvailable && activeCacheKey && summary.landcover_history?.change) {
      const change = summary.landcover_history.change;
      layers.push({
        id: 'landcover_change',
        url: `${backendUrl}/tiles/${activeCacheKey}/landcover_change/{z}/{x}/{y}.png?from_year=${change.from_year}&to_year=${change.to_year}`,
        attribution: 'Land-cover change',
        opacity: 0.9,
        zIndex: 430,
        bounds: bounds ?? undefined,
      });
    }
    return layers;
  }, [summary, overlayVisible, readingMode, syncKey, activeCacheKey, backendUrl, aoiGeojson, activeLayer, demStretch, ndviStretch, landcoverAvailable, ndviAvailable, changeAvailable]);

  const legendData = useMemo<{ title: string; subtitle?: string; gradient?: string; minLabel?: string; maxLabel?: string; classes?: LegendClass[] } | null>(() => {
    if (!summary || !overlayVisible) return null;
    if (activeLayer === 'dem' && summary.dem && isOk(summary.dem) && demStretch) {
      return {
        title: 'Elevation',
        subtitle: 'Copernicus DEM GLO-30 · 30 m',
        gradient: 'linear-gradient(90deg, #1A3A5C, #2E6B3A, #C8A84A, #F5F5F5)',
        minLabel: `${formatNumber(demStretch[0], 0)} m`,
        maxLabel: `${formatNumber(demStretch[1], 0)} m`,
      };
    }
    if (activeLayer === 'ndvi' && ndviAvailable && ndviStretch) {
      return {
        title: 'Vegetation · NDVI',
        subtitle: '0–1 scale; low values are drier or sparser cover',
        gradient: 'linear-gradient(90deg, #E9E5D6, #9DB66A, #3A6420)',
        minLabel: formatNumber(ndviStretch[0], 2),
        maxLabel: formatNumber(ndviStretch[1], 2),
      };
    }
    if (activeLayer === 'landcover' && summary.landcover && isOk(summary.landcover) && summary.landcover.classes) {
      return {
        title: `Land cover${summary.landcover.year ? ` · ${summary.landcover.year}` : ''}`,
        subtitle: 'Esri 10 m annual classification',
        classes: landcoverLegend(summary.landcover.classes),
      };
    }
    if (activeLayer === 'landcover_change' && summary.landcover_history?.change?.status === 'ok') {
      const change = summary.landcover_history.change;
      return {
        title: `Land-cover change · ${change.from_year}–${change.to_year}`,
        subtitle: `${formatNumber(change.changed_pct, 1)}% changed · stable land is transparent`,
        classes: [{
          label: 'Changed cell',
          color: '#ff7a45',
          value: `${formatNumber(change.changed_area_km2, 0)} km²`,
        }],
      };
    }
    return null;
  }, [summary, overlayVisible, activeLayer, demStretch, ndviStretch, ndviAvailable]);

  const pendingBackground = Object.entries(jobStates).filter(([indicator, state]) =>
    indicator !== 'rainfall' && (state === 'pending' || state === 'running')
  );
  const rainJobState = jobStates.rainfall;
  const offlineRunning = loading && !!offline;
  const currentStep = phase === 'success' ? 3 : hasBoundary ? 2 : 1;
  const isAttaching = Boolean(workspaceProjectId && phase === 'success');

  const layerOptions: Array<{ id: ThematicLayer; label: string; disabled: boolean }> = [
    { id: 'landcover', label: 'Land cover', disabled: !summary },
    { id: 'ndvi', label: 'NDVI', disabled: !ndviAvailable },
    { id: 'dem', label: 'Elevation', disabled: !summary?.dem },
    { id: 'landcover_change', label: 'Change', disabled: !changeAvailable },
  ];

  return (
    <div className="min-h-screen bg-void text-ink">
      <SiteHeader />
      <main className="relative z-10 mx-auto max-w-[1440px] px-5 pb-24 pt-6 sm:px-8 sm:pt-8">
        <header className="flex flex-col gap-5 border-b border-rule pb-6 lg:flex-row lg:items-end lg:justify-between">
          <div className="min-w-0">
            <p className="label text-signal">The Studio</p>
            <h1 className="display mt-2 max-w-[18ch] text-[2.35rem] leading-[1.04] tracking-[-0.03em] text-ink sm:text-[3rem]">
              Read a boundary. <span className="mark">Get the file.</span>
            </h1>
            <p className="mt-3 max-w-[62ch] text-[0.9375rem] leading-relaxed text-ink-2">
              Search a place, upload a boundary file, or draw on the map. You will get the finding first,
              its source beside it and the limit stated plainly.
            </p>
          </div>
          <ol className="flex w-fit shrink-0 items-center gap-1 rounded-full border border-rule bg-surface p-1 shadow-[0_14px_30px_-26px_rgba(23,25,24,0.5)]" aria-label="Progress">
            {STEP_LABELS.map(([number, label], index) => (
              <li
                key={number}
                aria-current={currentStep === index + 1 ? 'step' : undefined}
                className={`flex h-8 items-center gap-1.5 rounded-full px-3 font-mono text-[0.625rem] uppercase tracking-[0.1em] transition-colors duration-200 ${currentStep === index + 1 ? 'bg-signal text-[#FFFFFF] shadow-[0_4px_12px_-6px_rgba(194,59,37,0.7)]' : 'text-ink-3'}`}
              >
                <span>{number}</span>
                <span>{label}</span>
              </li>
            ))}
          </ol>
        </header>

        <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(380px,440px)] lg:items-start">
          <section className="order-2 space-y-3 lg:order-1">
            <div className="overflow-hidden rounded-2xl border border-rule bg-surface shadow-[0_30px_60px_-50px_rgba(23,25,24,0.4)]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule px-4 py-3 sm:px-5">
                <div className="flex min-w-0 items-center gap-2.5">
                  <MapPin className="h-4 w-4 shrink-0 text-signal" aria-hidden />
                  <span className="label text-ink-2">Boundary</span>
                  {hasBoundary ? (
                    <span className="truncate text-[0.8125rem] font-medium text-ink">
                      {boundaryLabel || 'Selected outline'}
                      {areaKm2 != null ? ` · ${formatArea(areaKm2)}` : ''}
                    </span>
                  ) : (
                    <span className="text-[0.8125rem] text-ink-3">Nothing selected yet</span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <label htmlFor="basemap" className="sr-only">Basemap</label>
                  <select
                    id="basemap"
                    value={basemap}
                    onChange={(event) => setBasemap(event.target.value as BasemapId)}
                    className="h-8 rounded-full border border-rule bg-void px-3 text-[0.75rem] text-ink-2 outline-none focus:border-signal"
                  >
                    {(['hybrid', 'satellite', 'terrain', 'light'] as BasemapId[]).map((id) => (
                      <option key={id} value={id}>{BASEMAPS[id].label}</option>
                    ))}
                  </select>
                  {hasBoundary && (
                    <button type="button" onClick={clearBoundary} className="btn btn-quiet h-8 px-2.5 text-[0.75rem]">
                      Clear
                    </button>
                  )}
                </div>
              </div>

              <div className="relative">
                <MapComponent
                  key={mapKey}
                  aoiGeoJSON={aoiGeojson}
                  onBoundingBoxCreated={handleBoundingBoxCreated}
                  onSaveFeatures={handleFeaturesChange}
                  viewBounds={viewBounds}
                  tileLayers={tileLayers}
                  points={fieldObservations.map((observation) => ({ id: observation.id, lon: observation.lon, lat: observation.lat }))}
                  basemap={basemap}
                />
                {legendData && overlayVisible && (
                  <MapLegend
                    title={legendData.title}
                    subtitle={legendData.subtitle}
                    gradient={legendData.gradient}
                    minLabel={legendData.minLabel}
                    maxLabel={legendData.maxLabel}
                    classes={legendData.classes}
                  />
                )}
              </div>

              {summary && (
                <div className="flex flex-wrap items-center justify-between gap-3 border-t border-rule px-4 py-3 sm:px-5">
                  <div className="flex items-center gap-2.5">
                    <Layers className="h-4 w-4 text-ink-3" aria-hidden />
                    <span className="label">Overlay</span>
                    <div className="flex flex-wrap gap-1.5">
                      {layerOptions.map((layer) => (
                        <button
                          key={layer.id}
                          type="button"
                          disabled={layer.disabled}
                          aria-pressed={activeLayer === layer.id && overlayVisible}
                          onClick={() => {
                            setActiveLayer(layer.id);
                            setOverlayVisible(true);
                          }}
                          className={`rounded-full border px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.08em] transition ${activeLayer === layer.id && overlayVisible ? 'border-signal bg-signal text-[#FFFFFF]' : 'border-rule bg-void text-ink-2 hover:border-line-2'} disabled:cursor-not-allowed disabled:opacity-40`}
                        >
                          {layer.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setOverlayVisible((value) => !value)}
                    className="text-[0.75rem] text-ink-3 underline decoration-line-2 underline-offset-4 hover:text-ink"
                  >
                    {overlayVisible ? 'Hide overlay' : 'Show overlay'}
                  </button>
                </div>
              )}
            </div>
            <p className="px-1 text-[0.75rem] leading-relaxed text-ink-3">
              Use the draw tools on the map to outline a custom site, or search / upload from the panel.
              The outline is pinned to the reading; every figure is measured within it.
            </p>
          </section>

          <aside className="rail order-1 p-5 sm:p-6 lg:order-2 lg:sticky lg:top-24">
            <div className="flex items-start justify-between gap-4 border-b border-rule pb-4">
              <div>
                <p className="label text-signal">Step 01</p>
                <h2 className="mt-1 font-display text-[1.7rem] leading-none tracking-[-0.02em] text-ink">
                  Set the boundary.
                </h2>
              </div>
              <span className="pt-1 text-right text-[0.75rem] leading-snug text-ink-3">Place<br />File<br />Draw</span>
            </div>

            <div className="mt-5">
              <label htmlFor="place-search" className="label">Search a place</label>
              <div className="mt-2 flex gap-2">
                <div className="relative min-w-0 flex-1">
                  <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-3" aria-hidden />
                  <input
                    id="place-search"
                    type="text"
                    value={searchQuery}
                    onChange={(event) => setSearchQuery(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter') {
                        event.preventDefault();
                        void runSearch();
                      }
                    }}
                    placeholder="District, conservancy, park…"
                    autoComplete="off"
                    className="h-11 w-full rounded-full border border-rule bg-void pl-9 pr-3 text-sm text-ink outline-none placeholder:text-ink-3 focus:border-signal"
                  />
                </div>
                <button
                  type="button"
                  onClick={() => void runSearch()}
                  disabled={searchBusy || searchQuery.trim().length < 3}
                  className="btn btn-ghost h-11 shrink-0 px-4 text-[0.8125rem] font-semibold"
                >
                  {searchBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : 'Search'}
                </button>
              </div>
              {searchError && <p className="mt-2 text-[0.75rem] leading-relaxed text-bare">{searchError}</p>}
              {searchResults.length > 0 && (
                <ul className="mt-2 overflow-hidden rounded-2xl border border-rule bg-surface">
                  {searchResults.map((result) => (
                    <li key={result.place_id} className="border-b border-rule/70 last:border-b-0">
                      <button
                        type="button"
                        onClick={() => void choosePlace(result)}
                        className="hoverline block w-full px-3.5 py-3 text-left text-[0.8125rem] leading-snug text-ink-2"
                      >
                        {result.display_name}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="mt-4 flex items-center justify-between gap-3">
              <p className="text-[0.75rem] text-ink-3">or</p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".geojson,.json,.kml,.kmz,.zip,.shp,.gpkg,application/geo+json,application/json"
                onChange={(event) => void handleUpload(event)}
                className="sr-only"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={uploadBusy}
                className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold"
              >
                {uploadBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileUp className="h-4 w-4" />}
                Upload a boundary
              </button>
            </div>

            {hasBoundary ? (
              <div className="mt-5 rounded-2xl border border-rule bg-void px-4 py-3.5">
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <p className="label">Boundary selected</p>
                    <p className="mt-1 truncate text-[0.875rem] font-medium text-ink">{boundaryLabel || 'Selected outline'}</p>
                    <p className="fig mt-1 text-[0.75rem] text-ink-3">{formatArea(areaKm2)} · polygon area, pinned for the reading</p>
                  </div>
                  <Check className="mt-0.5 h-4 w-4 shrink-0 text-signal" aria-hidden />
                </div>
              </div>
            ) : (
              <p className="mt-5 rounded-2xl border border-dashed border-line-2 bg-void px-4 py-3.5 text-[0.8125rem] leading-relaxed text-ink-3">
                Nothing selected yet. Search a place, upload a boundary file, or draw it on the map.
              </p>
            )}

            <div className="mt-6 border-t border-rule pt-5">
              <div className="flex items-center justify-between gap-3">
                <label className="label">Window</label>
                <span className="fig text-[0.6875rem] text-ink-3">{startDate || '—'} → {endDate || '—'}</span>
              </div>
              <div className="mt-3 flex flex-wrap items-end gap-3">
                <div>
                  <span className="text-[0.75rem] text-ink-3">{LOOKBACK_LABEL}</span>
                  <div role="group" aria-label="Lookback" className="segmented mt-1.5">
                    {LOOKBACKS.map((years) => (
                      <button
                        key={years}
                        type="button"
                        aria-pressed={!customStart && lookbackYears === years}
                        onClick={() => changeWindow(endDate, years)}
                        className="segmented-item"
                      >
                        {years}y
                      </button>
                    ))}
                    <button
                      type="button"
                      aria-pressed={Boolean(customStart)}
                      onClick={() => changeWindow(endDate, lookbackYears, customStart || startDate)}
                      className="segmented-item"
                    >
                      Custom
                    </button>
                  </div>
                </div>
                <div>
                  <label htmlFor="end-date" className="text-[0.75rem] text-ink-3">Ends</label>
                  <input
                    id="end-date"
                    type="date"
                    value={endDate}
                    max={today}
                    onChange={(event) => changeWindow(event.target.value, lookbackYears, customStart && customStart <= event.target.value ? customStart : '')}
                    className="mt-1.5 block h-9 rounded-lg border border-rule bg-void px-3 text-[0.8125rem] text-ink outline-none focus:border-signal"
                  />
                </div>
                {customStart && (
                  <div>
                    <label htmlFor="start-date" className="text-[0.75rem] text-ink-3">Starts</label>
                    <input
                      id="start-date"
                      type="date"
                      value={customStart}
                      max={endDate}
                      onChange={(event) => changeWindow(endDate, lookbackYears, event.target.value)}
                      className="mt-1.5 block h-9 rounded-lg border border-rule bg-void px-3 text-[0.8125rem] text-ink outline-none focus:border-signal"
                    />
                  </div>
                )}
              </div>
              <p className="mt-2.5 text-[0.75rem] leading-relaxed text-ink-3">
                The window is inclusive. Land-cover history uses the annual series available for the area; the pack states the years it used.
              </p>
              {!windowValid && endDate && (
                <p className="mt-2 text-[0.75rem] text-bare">Choose an end date on or before today.</p>
              )}
            </div>

            <details className="working mt-4" open>
              <summary>
                Rainfall product: {rainProduct === 'chirps' ? 'CHIRPS v3.0 · 5.6 km' : 'ERA5 · 27.8 km'}
              </summary>
              <div className="mt-1 flex flex-wrap gap-2">
                {([
                  ['chirps', 'CHIRPS v3.0 · 5.6 km', 'Observed satellite-gauge blend, daily 0.05° aggregated monthly. 1991–2020 normal. Land 60°N–60°S.'],
                  ['rainfall', 'ERA5 · 27.8 km', 'Modelled reanalysis, 0.25°. 1991–2020 normal. Explicit alternative and automatic fallback outside CHIRPS v3.0.'],
                ] as const).map(([value, label, note]) => (
                  <button
                    key={value}
                    type="button"
                    onClick={() => changeRainProduct(value)}
                    aria-pressed={rainProduct === value}
                    className={`flex-1 rounded-xl border px-3 py-2.5 text-left transition ${rainProduct === value ? 'border-signal bg-signal/[0.05]' : 'border-rule bg-surface hover:border-line-2'}`}
                  >
                    <span className="block text-[0.8125rem] font-semibold text-ink">{label}</span>
                    <span className="mt-0.5 block text-[0.6875rem] leading-snug text-ink-3">{note}</span>
                  </button>
                ))}
              </div>
              <p className="mt-2 text-[0.6875rem] leading-relaxed text-ink-3">
                {rainProduct === 'chirps' ? (
                  <>CHIRPS v3.0 data: UCSB Climate Hazards Center, processed by dynamical.org, CC-BY-4.0. Final months 1981–present; preliminary months are flagged. <Link href="/library/why-rainfall-numbers-changed" className="underline decoration-line-2 underline-offset-2">Why rainfall numbers change</Link> · <Link href="/sources" className="underline decoration-line-2 underline-offset-2">Sources &amp; licences</Link></>
                ) : (
                  <>ERA5: Copernicus Climate Change Service / ECMWF reanalysis via Earthmover Icechunk, CC-BY-4.0. <Link href="/sources" className="underline decoration-line-2 underline-offset-2">Sources &amp; licences</Link></>
                )}
              </p>
            </details>

            <div className="mt-5 border-t border-rule pt-5">
              {!offline ? (
                <button
                  type="button"
                  onClick={() => void handleRead()}
                  disabled={!hasBoundary || !windowValid || loading}
                  className="btn btn-primary h-12 w-full px-5 text-sm font-semibold"
                >
                  {loading ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Reading the boundary…
                    </>
                  ) : (
                    <>
                      Read this boundary
                      <ArrowRight className="h-4 w-4" />
                    </>
                  )}
                </button>
              ) : (
                <div className="rounded-2xl border border-caution/35 bg-[var(--stressed-wash)] px-4 py-4">
                  <div className="flex items-start gap-2.5">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-caution" aria-hidden />
                    <div>
                      <p className="text-[0.875rem] font-semibold text-ink">
                        {offline.bboxAreaKm2 != null && Math.abs(offline.bboxAreaKm2 - offline.areaKm2) > 1
                          ? `This boundary's bounding box is ${formatArea(offline.bboxAreaKm2)} (polygon area ${formatArea(offline.areaKm2)}) — above the live boundary-box limit of ${formatNumber(offline.limitKm2, 0)} km².`
                          : `This boundary is ${formatArea(offline.areaKm2)} — larger than the live limit of ${formatNumber(offline.limitKm2, 0)} km².`}
                      </p>
                      <p className="mt-1 text-[0.8125rem] leading-relaxed text-ink-2">
                        It can be read in the background at the resolution each source allows. The page
                        shows the work as it finishes; you can keep this tab open.
                      </p>
                    </div>
                  </div>
                  <ul className="mt-4 space-y-2">
                    {offline.plans.map((plan) => {
                      const indicator = plan.indicator || 'module';
                      const state = jobStates[indicator];
                      return (
                        <li key={indicator} className="flex items-baseline justify-between gap-3 border-t border-caution/20 pt-2 text-[0.75rem]">
                          <span className="text-ink-2">
                            <span className="font-mono uppercase tracking-[0.08em] text-ink-3">{indicator}</span>
                            {plan.resolution_m ? ` · ${plan.resolution_m} m` : plan.resolution_km ? ` · ${plan.resolution_km} km` : ''}
                            {plan.estimated_seconds ? ` · ~${Math.max(1, Math.round(plan.estimated_seconds / 60))} min` : ''}
                          </span>
                          <span className={`status ${state === 'ready' ? 'status-observed' : state === 'failed' || state === 'rejected' ? 'status-unconfirmed' : 'status-modelled'}`}>
                            {state ?? (plan.already_computed ? 'ready' : 'queued')}
                          </span>
                        </li>
                      );
                    })}
                  </ul>
                  <div className="mt-4 flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => void queueOffline()}
                      disabled={loading || offline.queued.length > 0}
                      className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold"
                    >
                      {loading || offlineRunning ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowRight className="h-4 w-4" />}
                      {offline.queued.length > 0 ? 'Reading in background…' : 'Read in background'}
                    </button>
                    <button
                      type="button"
                      onClick={() => setOffline(null)}
                      disabled={offline.queued.length > 0}
                      className="btn btn-quiet h-10 px-3 text-[0.8125rem]"
                    >
                      Use a smaller boundary
                    </button>
                  </div>
                </div>
              )}
            </div>

            {error && (
              <div role="alert" className="mt-4 rounded-2xl border border-bare/35 bg-[var(--bare-wash)] px-4 py-3.5">
                <p className="label text-bare">Could not complete the reading</p>
                <p className="mt-1.5 text-[0.8125rem] leading-relaxed text-ink-2">{error}</p>
                <p className="mt-1.5 text-[0.75rem] leading-relaxed text-ink-2">
                  What to try next: check the boundary is a valid polygon, shrink the time window, or{' '}
                  <Link href="/library/what-a-baseline-can-and-cannot-prove" className="underline decoration-line-2 underline-offset-2">read what a baseline can and cannot prove</Link>. Still stuck? <Link href="/contact" className="underline decoration-line-2 underline-offset-2">Contact us</Link>.
                </p>
              </div>
            )}

            {loading && !offline && (
              <div className="mt-4">
                <p className="fig text-[0.75rem] text-ink-2">Reading elevation, land cover, vegetation and rainfall…</p>
                <div className="scan mt-2 h-1 rounded-full bg-line/50" />
                <p className="mt-2 text-[0.75rem] leading-relaxed text-ink-3">
                  Large boundaries take a moment; rainfall is read from a prepared series and may finish after the first result appears.
                </p>
              </div>
            )}

            {phase === 'success' && liveSummary && (
              <div className="mt-5 border-t border-rule pt-5">
                <div className="flex items-start gap-2.5">
                  <Check className="mt-0.5 h-4 w-4 shrink-0 text-signal" aria-hidden />
                  <div>
                    <p className="text-[0.875rem] font-semibold text-ink">
                      Reading ready · {liveSummary.confidence?.label ?? 'scroll for the evidence'}
                    </p>
                    <p className="mt-1 text-[0.8125rem] leading-relaxed text-ink-2">
                      {windowStartLabel(startDate, endDate)} · {formatArea(areaKm2)}. The findings and evidence register are below the map.
                    </p>
                  </div>
                </div>
                {isAttaching && (
                  <p className="mt-2 text-[0.75rem] text-ink-3">Attaching this reading to your Evidence Room site…</p>
                )}
                <div className="mt-4 flex flex-wrap gap-2">
                  <button type="button" onClick={() => setPreviewOpen(true)} className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">
                    Preview draft &amp; pack
                    <ArrowUpRight className="h-4 w-4" />
                  </button>
                  {workspaceProjectId && (
                    <Link href="/workspace" className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">
                      Back to Evidence Room
                    </Link>
                  )}
                </div>
                {rainJobState && rainJobState !== 'ready' && rainJobState !== 'failed' && (
                  <p className="mt-3 flex items-center gap-2 text-[0.75rem] text-ink-3">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Rainfall series is being prepared in the background.
                  </p>
                )}
                {pendingBackground.length > 0 && (
                  <p className="mt-2 text-[0.75rem] leading-relaxed text-ink-3">
                    Preparing in the background: {pendingBackground.map(([indicator]) => indicator.replace('_', ' ')).join(', ')}.
                  </p>
                )}
                {rainJobState === 'failed' && (
                  <p className="mt-2 text-[0.75rem] text-caution">Rainfall could not be prepared for this outline. The rest of the reading is intact.</p>
                )}
              </div>
            )}

            <p className="mt-5 border-t border-rule pt-4 text-[0.75rem] leading-relaxed text-ink-3">
              Reading is free. The Baseline Pack is $2,500 per site; the Evidence Room starts at $500/month.{' '}
              <Link href="/pricing" className="link">Pricing</Link> · <Link href="/sample" className="link">Sample pack</Link>
            </p>
            {phase === 'success' && activeCacheKey && forgetState !== 'done' && (
              <button
                type="button"
                onClick={() => void forgetArea()}
                disabled={forgetState === 'working'}
                className="mt-2 text-[0.75rem] text-ink-3 underline decoration-line-2 underline-offset-4 hover:text-ink"
              >
                {forgetState === 'working' ? 'Removing cached series…' : 'Forget this area\'s cached series'}
              </button>
            )}
            {forgetState === 'done' && (
              <p className="mt-2 text-[0.75rem] leading-relaxed text-ink-3">
                Cached series removed for this outline. The boundary stays so you can read it again.
              </p>
            )}
            {forgetState === 'error' && (
              <p className="mt-2 text-[0.75rem] text-bare">Could not remove that series. Try again.</p>
            )}
          </aside>
        </div>

        {phase === 'success' && liveSummary && (
          <div className="mt-16 rise sm:mt-20">
            <StudioReading
              summary={liveSummary}
              windowStart={startDate}
              windowEnd={endDate}
              areaKm2={areaKm2}
              location={location}
              rainProduct={rainProduct}
              onOpenPack={() => setPreviewOpen(true)}
              fieldObservations={fieldObservations}
              fieldFileName={fieldFileName}
              fieldRows={fieldRows}
              onObservationsChange={(observations, fileName) => {
                setFieldObservations(observations);
                setFieldFileName(fileName);
              }}
              aoiGeojson={aoiGeojson}
              vegetation={vegetation}
              datasets={[...DATASETS]}
              onBuildVegetation={() => void buildVegetationSeries()}
              buildingVegetation={jobStates.vegetation_series === 'pending' || jobStates.vegetation_series === 'running'}
              vegetationJobState={jobStates.vegetation_series === 'pending' || jobStates.vegetation_series === 'running' ? jobStates.vegetation_series : null}
              vegetationNotice={jobStates.vegetation_series === 'failed' ? 'The background vegetation series could not be built for this outline. Retry below.' : null}
            />
          </div>
        )}

        {phase === 'success' && liveSummary && (
          <StudioPackPreview
            open={previewOpen}
            onClose={() => setPreviewOpen(false)}
            summary={liveSummary}
            windowStart={startDate}
            windowEnd={endDate}
            areaKm2={areaKm2}
            location={location}
            rainProduct={rainProduct}
            activeCacheKey={activeCacheKey}
            vegetation={vegetation}
            fieldObservations={fieldObservations}
            fieldRows={fieldRows}
            fieldFileName={fieldFileName}
            aoiGeojson={aoiGeojson}
          />
        )}
      </main>
    </div>
  );
}

function windowStartLabel(start: string, end: string): string {
  return start && end ? `${start} → ${end}` : 'Window';
}
