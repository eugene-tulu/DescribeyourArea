'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import Image from 'next/image';
import * as maplibregl from 'maplibre-gl';
import type { StyleSpecification } from 'maplibre-gl';
import type { Feature, FeatureCollection, Geometry } from 'geojson';
import 'maplibre-gl/dist/maplibre-gl.css';
import { BASEMAPS } from '@/lib/basemaps';
import type { WorkspaceProject } from '@/lib/portfolio';

interface PortfolioMapProps {
  projects: WorkspaceProject[];
  selectedId: string | null;
  onSelect: (id: string) => void;
}

type EvidenceLayer = 'status' | 'landcover' | 'ndvi';

const LANDCOVER_COLOURS: Record<string, string> = {
  Trees: '#2F5D3A',
  Crops: '#D8B26E',
  Rangeland: '#A3B18A',
  'Built Area': '#B85C38',
  Water: '#4B7F9A',
  Wetland: '#6A9C9C',
  Bare: '#C2B9A7',
};

const LANDCOVER_MATCH: unknown[] = ['match', ['get', 'landcover']];
for (const [name, colour] of Object.entries(LANDCOVER_COLOURS)) {
  LANDCOVER_MATCH.push(name, colour);
}
LANDCOVER_MATCH.push('#C9CEC8');

const EVIDENCE_LAYERS: Array<{ id: EvidenceLayer; label: string; source: string }> = [
  { id: 'status', label: 'Review state', source: 'Workspace status · live · not a verdict' },
  { id: 'landcover', label: 'Land cover', source: 'Esri 10 m Land Cover · 2023 · CC-BY-4.0' },
  { id: 'ndvi', label: 'NDVI', source: 'Landsat Collection 2 L2 · median composite · 20 m' },
];

function summaryOf(project: WorkspaceProject): { landcover?: string | null; ndvi?: number | null } {
  const summary = (project.last_summary ?? {}) as {
    landcover?: { dominant_class?: string | null };
    ndvi?: { mean?: number | null };
  };
  return {
    landcover: summary.landcover?.dominant_class ?? null,
    ndvi: typeof summary.ndvi?.mean === 'number' ? summary.ndvi.mean : null,
  };
}

maplibregl.setWorkerUrl('/maplibre-gl-worker.mjs');

const HYBRID_STYLE: StyleSpecification = (() => {
  const sources: StyleSpecification['sources'] = {};
  const layers: StyleSpecification['layers'] = [];
  BASEMAPS.hybrid.sources.forEach((source, index) => {
    const id = `base-${index}`;
    sources[id] = {
      type: 'raster', tiles: source.tiles, tileSize: 256,
      attribution: source.attribution, maxzoom: source.maxzoom ?? 19,
    };
    layers.push({
      id, type: 'raster', source: id,
      paint: { 'raster-fade-duration': 120, 'raster-opacity': source.opacity ?? 1 },
    });
  });
  return { version: 8, sources, layers };
})();

function coordsBbox(geojson: unknown): [number, number, number, number] | null {
  let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
  const walk = (node: unknown): void => {
    if (!Array.isArray(node)) return;
    if (typeof node[0] === 'number' && typeof node[1] === 'number') {
      minLon = Math.min(minLon, node[0]); maxLon = Math.max(maxLon, node[0]);
      minLat = Math.min(minLat, node[1]); maxLat = Math.max(maxLat, node[1]);
      return;
    }
    node.forEach(walk);
  };
  const visit = (value: unknown): void => {
    if (!value || typeof value !== 'object') return;
    const item = value as { type?: string; coordinates?: unknown; geometry?: unknown; features?: Array<{ geometry?: unknown }>; geometries?: unknown[] };
    if (item.type === 'FeatureCollection') (item.features ?? []).forEach((feature) => visit(feature.geometry));
    else if (item.type === 'Feature') visit(item.geometry);
    else if (item.type === 'GeometryCollection') (item.geometries ?? []).forEach(visit);
    else walk(item.coordinates);
  };
  visit(geojson);
  return Number.isFinite(minLon) ? [minLon, minLat, maxLon, maxLat] : null;
}

function featuresOf(project: WorkspaceProject): Feature<Geometry>[] {
  const raw = project.geojson as unknown as {
    type?: string; geometry?: Geometry; features?: Array<{ type?: string; geometry?: Geometry; properties?: Record<string, unknown> }>;
  } | null;
  if (!raw) return [];
  let geometries: Geometry[] = [];
  if (raw.type === 'FeatureCollection') {
    geometries = (raw.features ?? []).map((feature) => feature.geometry).filter((geometry): geometry is Geometry => Boolean(geometry));
  } else if (raw.type === 'Feature') {
    if (raw.geometry) geometries = [raw.geometry];
  } else if (raw.geometry) {
    geometries = [raw.geometry];
  } else if (raw.type) {
    geometries = [raw as unknown as Geometry];
  }
  return geometries.map((geometry) => ({
    type: 'Feature',
    properties: { id: project.id, name: project.name },
    geometry,
  }));
}

function EmptyPortfolioVisual() {
  return (
    <div className="relative h-full min-h-[380px] w-full overflow-hidden">
      <Image src="/images/hero-map-ndvi.webp" alt="Sample land-cover and vegetation map of KwaNojoli, Eastern Cape" fill priority sizes="(max-width: 1024px) 100vw, 620px" className="object-cover" />
      <div className="absolute inset-0 bg-gradient-to-t from-[#0d1c13]/95 via-[#0d1c13]/35 to-transparent" />
      <div className="absolute left-5 top-5 flex flex-wrap items-center gap-2">
        <span className="rounded-full border border-[#F4F0E6]/25 bg-[#14271d]/70 px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-[#F4F0E6] backdrop-blur">Sample · Eastern Cape</span>
        <span className="rounded-full border border-[#F4F0E6]/20 bg-[#14271d]/55 px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-[#E8E2D3] backdrop-blur">NDVI · Landsat</span>
      </div>
      <div className="absolute bottom-3 left-3 right-4 max-w-[22rem] rounded-2xl border border-[#F4F0E6]/20 bg-[#14271d]/90 px-4 py-3.5 shadow-[0_20px_40px_-24px_rgba(0,0,0,0.75)] backdrop-blur">
        <p className="font-mono text-[0.625rem] uppercase tracking-[0.14em] text-[#E8C98D]">Your room starts here</p>
        <p className="serif mt-1.5 text-[1.65rem] leading-[1.03] tracking-[-0.02em] text-[#F4F0E6]">
          One boundary. Then the map becomes <span className="italic text-[#E8C98D]">yours.</span>
        </p>
        <p className="mt-2 text-[0.75rem] leading-relaxed text-[#D5E0D8]">
          Add a site boundary below. Every reading lands on this map with its evidence, version and reviewer link attached.
        </p>
      </div>
    </div>
  );
}

export default function PortfolioMap({ projects, selectedId, onSelect }: PortfolioMapProps) {
  if (projects.length === 0) return <EmptyPortfolioVisual />;
  return <LivePortfolioMap projects={projects} selectedId={selectedId} onSelect={onSelect} />;
}

function LivePortfolioMap({ projects, selectedId, onSelect }: PortfolioMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const markersRef = useRef<maplibregl.Marker[]>([]);
  const selectRef = useRef(onSelect);
  const fitKeyRef = useRef('');
  const selectedKeyRef = useRef('');
  const [ready, setReady] = useState(false);
  const [layer, setLayer] = useState<EvidenceLayer>('status');
  selectRef.current = onSelect;

  const collection = useMemo<FeatureCollection>(() => ({
    type: 'FeatureCollection',
    features: projects.flatMap((project) => featuresOf(project)).map((feature) => {
      const id = feature.properties?.id;
      const project = projects.find((row) => row.id === id);
      const summary = project ? summaryOf(project) : {};
      return {
        ...feature,
        properties: {
          ...feature.properties,
          selected: id === selectedId,
          status: project?.review_status ?? (project?.last_summary ? 'read' : 'draft'),
          landcover: summary.landcover ?? null,
          ndvi: summary.ndvi ?? null,
        },
      };
    }),
  }), [projects, selectedId]);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: HYBRID_STYLE,
      center: [25.6, -32.6],
      zoom: 4,
      maxZoom: 18,
      attributionControl: { compact: true },
    });
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');
    map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-right');
    map.on('load', () => {
      map.addSource('sites', { type: 'geojson', data: collection });
      map.addLayer({
        id: 'sites-fill', type: 'fill', source: 'sites',
        paint: {
          'fill-color': ['case', ['==', ['get', 'selected'], true], '#E44B32',
            ['==', ['get', 'status'], 'needs_review'], '#D99A52',
            ['==', ['get', 'status'], 'read'], '#BFD8C7', '#C9CEC8'],
          'fill-opacity': ['case', ['==', ['get', 'selected'], true], 0.32,
            ['==', ['get', 'status'], 'needs_review'], 0.24, 0.15],
        },
      });
      map.addLayer({
        id: 'sites-line', type: 'line', source: 'sites',
        paint: {
          'line-color': ['case', ['==', ['get', 'selected'], true], '#F2EFE7',
            ['==', ['get', 'status'], 'needs_review'], '#F0B26B',
            ['==', ['get', 'status'], 'read'], '#F2EFE7', '#D6D9D2'],
          'line-width': ['case', ['==', ['get', 'selected'], true], 3.2, 1.8],
          'line-opacity': 0.95,
        },
      });
      map.on('click', 'sites-fill', (event) => {
        const feature = event.features?.[0];
        const id = feature?.properties?.id as string | undefined;
        if (id) selectRef.current(id);
      });
      map.on('mouseenter', 'sites-fill', () => { map.getCanvas().style.cursor = 'pointer'; });
      map.on('mouseleave', 'sites-fill', () => { map.getCanvas().style.cursor = ''; });
      setReady(true);
    });
    mapRef.current = map;
    const observer = new ResizeObserver(() => map.resize());
    observer.observe(containerRef.current);
    return () => {
      observer.disconnect();
      markersRef.current.forEach((marker) => marker.remove());
      markersRef.current = [];
      map.remove();
      mapRef.current = null;
      setReady(false);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!ready) return;
    const map = mapRef.current;
    if (!map) return;
    const source = map.getSource('sites') as maplibregl.GeoJSONSource | undefined;
    source?.setData(collection);

    markersRef.current.forEach((marker) => marker.remove());
    markersRef.current = [];
    for (const project of projects) {
      const bbox = coordsBbox(project.geojson);
      if (!bbox) continue;
      const lng = (bbox[0] + bbox[2]) / 2;
      const lat = (bbox[1] + bbox[3]) / 2;
      const element = document.createElement('button');
      element.type = 'button';
      element.className = `portfolio-pin${project.id === selectedId ? ' is-selected' : ''}`;
      element.dataset.status = project.review_status === 'needs_review' ? 'review' : project.last_summary ? 'read' : 'draft';
      const dot = document.createElement('span');
      dot.className = 'portfolio-pin-dot';
      const label = document.createElement('span');
      label.className = 'portfolio-pin-label';
      label.textContent = project.name;
      element.appendChild(dot);
      element.appendChild(label);
      element.title = `${project.name} · select site`;
      element.addEventListener('click', (event) => {
        event.stopPropagation();
        selectRef.current(project.id);
      });
      const marker = new maplibregl.Marker({ element, anchor: 'left' }).setLngLat([lng, lat]).addTo(map);
      markersRef.current.push(marker);
    }
  }, [projects, selectedId, collection, ready]);

  useEffect(() => {
    if (!ready) return;
    const map = mapRef.current;
    if (!map) return;
    let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
    for (const project of projects) {
      const bbox = coordsBbox(project.geojson);
      if (!bbox) continue;
      minLon = Math.min(minLon, bbox[0]); minLat = Math.min(minLat, bbox[1]);
      maxLon = Math.max(maxLon, bbox[2]); maxLat = Math.max(maxLat, bbox[3]);
    }
    if (!Number.isFinite(minLon)) return;
    const key = `${projects.map((project) => project.id).join(',')}:${minLon.toFixed(3)},${minLat.toFixed(3)},${maxLon.toFixed(3)},${maxLat.toFixed(3)}`;
    if (fitKeyRef.current === key) return;
    fitKeyRef.current = key;
    map.fitBounds([[minLon, minLat], [maxLon, maxLat]], { padding: { top: 100, bottom: 110, left: 90, right: 190 }, maxZoom: 11, duration: 0 });
  }, [projects, ready]);

  useEffect(() => {
    if (!ready) return;
    const map = mapRef.current;
    if (!map || !map.getLayer('sites-fill')) return;
    if (layer === 'landcover') {
      map.setPaintProperty('sites-fill', 'fill-color', LANDCOVER_MATCH as never);
      map.setPaintProperty('sites-fill', 'fill-opacity', ['case', ['==', ['get', 'selected'], true], 0.78, 0.72]);
    } else if (layer === 'ndvi') {
      map.setPaintProperty('sites-fill', 'fill-color', [
        'case', ['==', ['get', 'ndvi'], null], '#C9CEC8',
        ['interpolate', ['linear'], ['get', 'ndvi'],
          0, '#D8B26E', 0.2, '#BFC08A', 0.4, '#7FA36B', 0.6, '#3F7A4D', 0.8, '#1F5233'],
      ]);
      map.setPaintProperty('sites-fill', 'fill-opacity', ['case', ['==', ['get', 'selected'], true], 0.82, 0.72]);
    } else {
      map.setPaintProperty('sites-fill', 'fill-color', [
        'case', ['==', ['get', 'selected'], true], '#E44B32',
        ['==', ['get', 'status'], 'needs_review'], '#D99A52',
        ['==', ['get', 'status'], 'read'], '#BFD8C7', '#C9CEC8',
      ]);
      map.setPaintProperty('sites-fill', 'fill-opacity', [
        'case', ['==', ['get', 'selected'], true], 0.32,
        ['==', ['get', 'status'], 'needs_review'], 0.24, 0.15,
      ]);
    }
  }, [layer, ready]);

  useEffect(() => {
    if (!ready || !selectedId) return;
    const map = mapRef.current;
    if (!map || selectedKeyRef.current === selectedId) return;
    const project = projects.find((row) => row.id === selectedId);
    const bbox = project ? coordsBbox(project.geojson) : null;
    if (!bbox) return;
    selectedKeyRef.current = selectedId;
    map.fitBounds([[bbox[0], bbox[1]], [bbox[2], bbox[3]]], {
      padding: { top: 80, bottom: 80, left: 110, right: 300 },
      maxZoom: 14,
      duration: 650,
    });
  }, [selectedId, projects, ready]);

  return (
    <div className="relative h-full min-h-[380px] w-full">
      <div className="absolute inset-0">
        <div ref={containerRef} className="h-full w-full" />
      </div>
      <div className="pointer-events-none absolute left-4 top-4 flex flex-wrap items-center gap-2">
        <span className="rounded-full border border-[#F2EFE7]/25 bg-[#171918]/70 px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-[#F2EFE7] backdrop-blur">
          Portfolio map
        </span>
        <span className="rounded-full border border-[#F2EFE7]/20 bg-[#171918]/55 px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-[#E8E2D3] backdrop-blur">
          {projects.length} site{projects.length === 1 ? '' : 's'}
        </span>
      </div>
      <div className="absolute bottom-4 left-4 z-10 flex max-w-[calc(100%-2rem)] flex-col gap-2">
        <div className="pointer-events-auto flex w-fit flex-wrap items-center gap-1 rounded-full border border-[#F2EFE7]/20 bg-[#171918]/85 p-1 text-[#F2EFE7] backdrop-blur">
          {EVIDENCE_LAYERS.map((option) => (
            <button
              key={option.id}
              type="button"
              onClick={() => setLayer(option.id)}
              aria-pressed={layer === option.id}
              className={`rounded-full px-2.5 py-1 text-[0.625rem] font-medium uppercase tracking-[0.08em] transition ${layer === option.id ? 'bg-[#F2EFE7] text-[#171918]' : 'text-[#F2EFE7]/70 hover:text-[#F2EFE7]'}`}
            >
              {option.label}
            </button>
          ))}
        </div>
        <p className="pointer-events-none w-fit max-w-[320px] rounded-full border border-[#F2EFE7]/15 bg-[#171918]/75 px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.08em] text-[#F2EFE7]/80 backdrop-blur">
          {EVIDENCE_LAYERS.find((entry) => entry.id === layer)?.source}
        </p>
      </div>
    </div>
  );
}
