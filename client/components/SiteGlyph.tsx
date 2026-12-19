'use client';

import { useMemo } from 'react';
import type { WorkspaceProject } from '@/lib/portfolio';

type Ring = Array<[number, number]>;

function polygonsOf(geometry: unknown): Ring[][] {
  const shape = geometry as { type?: string; coordinates?: unknown; geometry?: unknown; features?: Array<{ geometry?: unknown }> } | null;
  if (!shape) return [];
  if (shape.type === 'FeatureCollection') return (shape.features ?? []).flatMap((feature) => polygonsOf(feature.geometry));
  if (shape.type === 'Feature') return polygonsOf(shape.geometry);
  if (shape.type === 'Polygon') {
    const rings = shape.coordinates as Ring[];
    return Array.isArray(rings) && rings.length ? [rings] : [];
  }
  if (shape.type === 'MultiPolygon') {
    const polygons = shape.coordinates as Ring[][];
    return Array.isArray(polygons) ? polygons.filter((rings) => rings?.length) : [];
  }
  return [];
}

function hash(input: string): number {
  let value = 2166136261;
  for (let i = 0; i < input.length; i += 1) {
    value ^= input.charCodeAt(i);
    value = Math.imul(value, 16777619);
  }
  return Math.abs(value);
}

function toneOf(review?: string | null): { stroke: string; fill: string; pin: string } {
  if (review === 'needs_review') return { stroke: '#8A4B1A', fill: 'rgba(138,75,26,0.22)', pin: '#B86B2A' };
  if (review === 'resolved') return { stroke: '#3A6420', fill: 'rgba(58,100,32,0.22)', pin: '#4F7C2D' };
  return { stroke: '#1E4A31', fill: 'rgba(30,74,49,0.20)', pin: '#1E4A31' };
}

export function SiteGlyph({
  project,
  className,
  rounded = 'rounded-xl',
}: {
  project: Pick<WorkspaceProject, 'id' | 'geojson' | 'review_status' | 'last_summary' | 'name'>;
  className?: string;
  rounded?: string;
}) {
  const { paths, centroid, viewBox } = useMemo(() => {
    const polygons = polygonsOf(project.geojson);
    const all = polygons.flatMap((rings) => rings[0] ?? []);
    if (!all.length) return { paths: [] as string[], centroid: null as null | [number, number], viewBox: '0 0 320 200' };
    let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
    for (const [lon, lat] of all) {
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
      minLon = Math.min(minLon, lon); maxLon = Math.max(maxLon, lon);
      minLat = Math.min(minLat, lat); maxLat = Math.max(maxLat, lat);
    }
    const width = 320, height = 200, pad = 28;
    const spanLon = maxLon - minLon || 1e-6;
    const spanLat = maxLat - minLat || 1e-6;
    const scale = Math.min((width - pad * 2) / spanLon, (height - pad * 2) / spanLat);
    const offsetX = (width - spanLon * scale) / 2;
    const offsetY = (height - spanLat * scale) / 2;
    const project2d = ([lon, lat]: [number, number]) => [
      offsetX + (lon - minLon) * scale,
      height - (offsetY + (lat - minLat) * scale),
    ] as const;
    const pathList = polygons.map((rings) => rings.map((ring) => {
      const pts = ring.map(project2d);
      return pts.map(([x, y], index) => `${index === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)}`).join(' ') + ' Z';
    }).join(' '));
    const centerLon = (minLon + maxLon) / 2;
    const centerLat = (minLat + maxLat) / 2;
    return { paths: pathList, centroid: project2d([centerLon, centerLat]), viewBox: `0 0 ${width} ${height}` };
  }, [project.geojson]);

  const seed = useMemo(() => hash(project.id || project.name), [project.id, project.name]);
  const tone = toneOf(project.review_status);
  const gradientId = `glyph-bg-${seed}`;
  const patternId = `glyph-grid-${seed}`;

  const blobs = useMemo(() => {
    let state = seed;
    const next = () => {
      state = (state * 1664525 + 1013904223) % 4294967296;
      return state / 4294967296;
    };
    const palette = ['#2F5D3A', '#9E9B6A', '#C89A4E', '#54796F', '#3A6B42'];
    return Array.from({ length: 7 }, (_, index) => ({
      cx: 25 + next() * 270,
      cy: 20 + next() * 160,
      rx: 34 + next() * 70,
      ry: 20 + next() * 48,
      color: palette[(index + Math.floor(next() * 3)) % palette.length],
      opacity: 0.16 + next() * 0.13,
      rotate: Math.round(next() * 60 - 30),
    }));
  }, [seed]);

  return (
    <div className={`relative overflow-hidden ${rounded} bg-[#E8E2D3] ${className ?? ''}`}>
      <svg viewBox={viewBox} preserveAspectRatio="xMidYMid slice" className="absolute inset-0 h-full w-full" role="img" aria-label={`Boundary sketch for ${project.name}`}>
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#F0EADB" />
            <stop offset="100%" stopColor="#DDD7C5" />
          </linearGradient>
          <pattern id={patternId} width="26" height="26" patternUnits="userSpaceOnUse">
            <path d="M 26 0 L 0 0 0 26" fill="none" stroke="rgba(26,33,29,0.08)" strokeWidth="0.7" />
          </pattern>
        </defs>
        <rect width="320" height="200" fill={`url(#${gradientId})`} />
        <rect width="320" height="200" fill={`url(#${patternId})`} />
        {blobs.map((blob, index) => (
          <ellipse
            key={index}
            cx={blob.cx}
            cy={blob.cy}
            rx={blob.rx}
            ry={blob.ry}
            fill={blob.color}
            opacity={blob.opacity}
            transform={`rotate(${blob.rotate} ${blob.cx} ${blob.cy})`}
          />
        ))}
        <path d="M-20 154 C 60 124, 118 176, 192 146 S 300 116, 350 138" fill="none" stroke="rgba(26,33,29,0.13)" strokeWidth="1.2" />
        <path d="M-20 92 C 52 72, 104 108, 178 78 S 286 52, 350 74" fill="none" stroke="rgba(26,33,29,0.10)" strokeWidth="1" />
        {paths.map((path, index) => (
          <g key={index}>
            <path d={path} fill={tone.fill} fillRule="evenodd" stroke="#FAF7EE" strokeWidth="4.5" strokeLinejoin="round" opacity="0.85" />
            <path d={path} fill={tone.fill} fillRule="evenodd" stroke={tone.stroke} strokeWidth="2" strokeLinejoin="round" />
          </g>
        ))}
        {centroid && (
          <>
            <circle cx={centroid[0]} cy={centroid[1]} r="9" fill={tone.pin} opacity="0.18" />
            <circle cx={centroid[0]} cy={centroid[1]} r="4" fill={tone.pin} stroke="#FAF7EE" strokeWidth="1.6" />
          </>
        )}
      </svg>
      <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#17261e]/25 via-transparent to-transparent" />
    </div>
  );
}
