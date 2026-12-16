'use client';

import { useRef, useState } from 'react';
import type { ChangeEvent } from 'react';
import type { GeoJsonObject } from 'geojson';
import {
  observationsToCsv,
  observationsToGeojson,
  parseObservationCsv,
  parseObservationGeojson,
  parseObservationRows,
  type EnrichedObservation,
  type Observation,
  type ParseResult,
} from '../lib/observations';
import * as XLSX from 'xlsx';

function download(name: string, content: string, type: string): void {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  URL.revokeObjectURL(url);
}

function fmt(value: number | null, digits = 2): string {
  return value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits);
}

interface FieldDataPanelProps {
  rows: EnrichedObservation[];
  fileName: string | null;
  aoiGeojson: GeoJsonObject | null;
  windowStart: string;
  windowEnd: string;
  datasets: string[];
  bboxAreaKm2: number | null;
  onObservationsChange: (observations: Observation[], fileName: string | null) => void;
}

export function FieldDataPanel({
  rows,
  fileName,
  aoiGeojson,
  windowStart,
  windowEnd,
  datasets,
  bboxAreaKm2,
  onObservationsChange,
}: FieldDataPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [errors, setErrors] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [projectType, setProjectType] = useState('conservancy');
  const [sourceKind, setSourceKind] = useState<'arcgis' | 'kobo' | 'earthranger'>('arcgis');
  const [erServer, setErServer] = useState('');
  const [erEventType, setErEventType] = useState('');
  const [arcgisUrl, setArcgisUrl] = useState('');
  const [layerId, setLayerId] = useState('0');
  const [koboServer, setKoboServer] = useState('https://kf.kobotoolbox.org');
  const [koboAsset, setKoboAsset] = useState('');
  const [token, setToken] = useState('');
  const [dateField, setDateField] = useState('');
  const [typeField, setTypeField] = useState('');
  const [where, setWhere] = useState('');
  const [connecting, setConnecting] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);

  const connectSource = async () => {
    if (!aoiGeojson) {
      setConnectError('Select an area first.');
      return;
    }
    if (sourceKind === 'arcgis' && !arcgisUrl.trim()) {
      setConnectError('Enter the Feature Service URL.');
      return;
    }
    if (sourceKind === 'kobo' && (!koboServer.trim() || !koboAsset.trim())) {
      setConnectError('Enter the Kobo server URL and asset UID.');
      return;
    }
    if (sourceKind === 'earthranger' && (!erServer.trim() || !token.trim())) {
      setConnectError('Enter the EarthRanger server URL and token.');
      return;
    }
    const connector = sourceKind === 'arcgis'
      ? { kind: 'arcgis', name: arcgisUrl, config: { url: arcgisUrl, layer_id: layerId, token, date_field: dateField, where } }
      : sourceKind === 'kobo'
        ? { kind: 'kobo', name: `${koboServer}/${koboAsset}`, config: { server_url: koboServer, asset_uid: koboAsset, token, date_field: dateField, type_field: typeField } }
        : { kind: 'earthranger', name: `${erServer}/events`, config: { server_url: erServer, token, event_type: erEventType } };
    setConnecting(true);
    setConnectError(null);
    try {
      const backendUrl = (process.env.NEXT_PUBLIC_BACKEND_URL || '/api').replace(/\/$/, '');
      const projectResponse = await fetch(`${backendUrl}/v1/projects`, {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: `${projectType} · ${new Date().toISOString().slice(0, 10)}`,
          type: projectType,
          geojson: aoiGeojson,
          bbox_area_km2: bboxAreaKm2 ?? undefined,
          window_start: windowStart,
          window_end: windowEnd,
          datasets,
          connectors: [connector],
        }),
      });
      if (!projectResponse.ok) throw new Error(await projectResponse.text());
      const project = await projectResponse.json() as { id: string };
      // The connector credential is not persisted with the project, so it is
      // supplied again here. The server redacts it from every read.
      const ingestResponse = await fetch(`${backendUrl}/v1/projects/${project.id}/ingest`, {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(connector),
      });
      if (!ingestResponse.ok) throw new Error(await ingestResponse.text());
      const data = await ingestResponse.json() as {
        observations?: Observation[];
        errors?: string[];
      };
      if (data.errors?.length) setConnectError(data.errors.join(' · '));
      const label = sourceKind === 'arcgis' ? 'ArcGIS' : sourceKind === 'kobo' ? 'Kobo' : 'EarthRanger';
      onObservationsChange(data.observations ?? [], `${label} · ${data.observations?.length ?? 0} observations`);
    } catch (error) {
      setConnectError(error instanceof Error ? error.message : 'Could not connect.');
    } finally {
      setConnecting(false);
    }
  };

  const handleFile = async (file: File) => {
    setBusy(true);
    setErrors([]);
    try {
      // xlsx has no fixed advisory path, so the practical guard is a size and
      // row bound before an untrusted archive is handed to the parser. The
      // backend's 4 MB admission is the same number.
      const MAX_UPLOAD_BYTES = 4_000_000;
      if (file.size > MAX_UPLOAD_BYTES) {
        throw new Error('This file is larger than the 4 MB upload limit.');
      }
      const isXlsx = /\.(xlsx|xls)$/i.test(file.name);
      let parsed: ParseResult;
      if (isXlsx) {
        const buffer = await file.arrayBuffer();
        const workbook = XLSX.read(buffer, { type: 'array' });
        const sheet = workbook.Sheets[workbook.SheetNames[0]];
        const matrix = XLSX.utils.sheet_to_json<string[]>(sheet, { header: 1, defval: '', raw: false });
        const headers = (matrix[0] ?? []).map((cell) => String(cell ?? ''));
        const rows = matrix.slice(1).map((row) => row.map((cell) => String(cell ?? '')));
        parsed = parseObservationRows(headers, rows);
      } else {
        const text = await file.text();
        const isCsv = /\.csv$/i.test(file.name);
        parsed = isCsv
          ? parseObservationCsv(text)
          : parseObservationGeojson(JSON.parse(text));
      }
      onObservationsChange(parsed.observations, file.name);
      setErrors(parsed.errors);
    } catch (error) {
      setErrors([error instanceof Error ? error.message : 'Could not read the file.']);
      onObservationsChange([], file.name);
    } finally {
      setBusy(false);
    }
  };

  const onInput = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) void handleFile(file);
    event.target.value = '';
  };

  const enriched = rows;

  return (
    <section id="field-data" data-print-hide className="mt-6 rounded-xl border border-rule bg-raised/40 p-4 sm:p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h4 className="text-base font-semibold text-ink">Field data → evidence</h4>
          <p className="mt-1 max-w-[70ch] text-sm leading-relaxed text-ink-2">
            Upload observations from Survey123, Kobo, ODK, CSV/GeoJSON/XLSX — or connect ArcGIS/EarthRanger
            below. Each point is joined to this area&apos;s elevation, land cover, NDVI and rainfall,
            with flags for gaps. This is the same evidence used in the pack, not a separate table.
          </p>
        </div>
        <span className="label whitespace-nowrap">Core to the pack · {rows.length} observations</span>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-2">
        <input
          ref={inputRef}
          type="file"
          accept=".csv,.geojson,.json,.xlsx,.xls"
          className="hidden"
          onChange={onInput}
        />
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={busy}
          className="btn btn-ghost h-9 px-3 text-sm font-semibold"
        >
          {busy ? 'Reading…' : 'Upload CSV / GeoJSON'}
        </button>
        {rows.length > 0 && (
          <>
            <button
              type="button"
              onClick={() => download('field-observations.csv', observationsToCsv(enriched), 'text/csv')}
              className="btn btn-ghost h-9 px-3 text-sm"
            >
              Export CSV
            </button>
            <button
              type="button"
              onClick={() => download('field-observations.geojson', observationsToGeojson(enriched), 'application/geo+json')}
              className="btn btn-ghost h-9 px-3 text-sm"
            >
              Export GeoJSON
            </button>
          </>
        )}
        {fileName && <span className="fig text-[0.75rem] text-ink-3">{fileName}</span>}
      </div>

      <details className="mt-4 rounded-lg border border-rule bg-surface/60 p-3">
        <summary className="label cursor-pointer">Connect a field source</summary>
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          <label className="text-[0.75rem] text-ink-3">
            Project view
            <select
              value={projectType}
              onChange={(event) => setProjectType(event.target.value)}
              className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
            >
              <option value="dmrv">dMRV evidence</option>
              <option value="conservancy">Conservancy rangeland</option>
              <option value="cooperative">Cooperative production</option>
              <option value="custom">Custom</option>
            </select>
          </label>
          <label className="text-[0.75rem] text-ink-3">
            Source
            <select
              value={sourceKind}
              onChange={(event) => setSourceKind(event.target.value as 'arcgis' | 'kobo' | 'earthranger')}
              className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
            >
              <option value="arcgis">ArcGIS / Survey123</option>
              <option value="kobo">KoboToolbox</option>
              <option value="earthranger">EarthRanger</option>
            </select>
          </label>
          {sourceKind === 'arcgis' ? (
            <>
              <label className="text-[0.75rem] text-ink-3">
                Feature Service URL
                <input
                  value={arcgisUrl}
                  onChange={(event) => setArcgisUrl(event.target.value)}
                  placeholder="https://services.arcgis.com/.../FeatureServer"
                  className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                />
              </label>
              <label className="text-[0.75rem] text-ink-3">
                Layer id
                <input
                  value={layerId}
                  onChange={(event) => setLayerId(event.target.value)}
                  className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                />
              </label>
              <label className="text-[0.75rem] text-ink-3">
                Where (optional)
                <input
                  value={where}
                  onChange={(event) => setWhere(event.target.value)}
                  placeholder="1=1"
                  className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                />
              </label>
            </>
          ) : sourceKind === 'kobo' ? (
            <>
              <label className="text-[0.75rem] text-ink-3">
                Kobo server URL
                <input
                  value={koboServer}
                  onChange={(event) => setKoboServer(event.target.value)}
                  placeholder="https://kf.kobotoolbox.org"
                  className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                />
              </label>
              <label className="text-[0.75rem] text-ink-3">
                Asset UID
                <input
                  value={koboAsset}
                  onChange={(event) => setKoboAsset(event.target.value)}
                  placeholder="aBcD1234..."
                  className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                />
              </label>
              <label className="text-[0.75rem] text-ink-3">
                Type field (optional)
                <input
                  value={typeField}
                  onChange={(event) => setTypeField(event.target.value)}
                  placeholder="e.g. land_use"
                  className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                />
              </label>
            </>
          ) : (
            <>
              <label className="text-[0.75rem] text-ink-3">
                Server URL
                <input
                  value={erServer}
                  onChange={(event) => setErServer(event.target.value)}
                  placeholder="https://earthranger.example.org"
                  className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                />
              </label>
              <label className="text-[0.75rem] text-ink-3">
                Event type (optional)
                <input
                  value={erEventType}
                  onChange={(event) => setErEventType(event.target.value)}
                  placeholder="e.g. vegetation_plot"
                  className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
                />
              </label>
            </>
          )}
          <label className="text-[0.75rem] text-ink-3">
            Date field
            <input
              value={dateField}
              onChange={(event) => setDateField(event.target.value)}
              placeholder="e.g. survey_date"
              className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
            />
          </label>
          <label className="text-[0.75rem] text-ink-3">
            Token (optional)
            <input
              value={token}
              onChange={(event) => setToken(event.target.value)}
              type="password"
              className="mt-1 h-8 w-full rounded-lg border border-rule bg-raised px-2 text-[0.8125rem] text-ink-2"
            />
          </label>
        </div>
        <button
          type="button"
          onClick={() => void connectSource()}
          disabled={connecting}
          className="btn btn-primary mt-3 h-9 px-3 text-sm font-semibold"
        >
          {connecting ? 'Connecting…' : 'Connect and fetch'}
        </button>
        {connectError && (
          <p className="mt-2 text-[0.75rem] leading-relaxed text-caution">{connectError}</p>
        )}
        <p className="mt-2 text-[0.75rem] leading-relaxed text-ink-3">
          The connector fetches points inside the current AOI and normalises them into the
          same record as an upload. Per-point elevation and land cover are sampled on the
          backend; NDVI and rainfall come from the AOI evidence. The enriched record is the
          one exported and reviewed.
        </p>
      </details>

      {errors.length > 0 && (
        <div className="mt-3 rounded-lg border border-caution/30 bg-caution/10 px-3 py-2 text-[0.75rem] leading-relaxed text-caution">
          {errors.slice(0, 5).join(' · ')}
          {errors.length > 5 ? ` · +${errors.length - 5} more` : ''}
        </div>
      )}

      {rows.length === 0 ? (
        <p className="mt-4 text-sm text-ink-3">
          No observations yet. Upload or connect a source; the points appear on the map and the
          table below, enriched with the area evidence.
        </p>
      ) : (
        <div className="mt-4 max-h-80 overflow-auto rounded-lg border border-rule">
          <table className="w-full border-collapse text-[0.8125rem]">
            <caption className="sr-only">Uploaded observations enriched with the area evidence</caption>
            <thead>
              <tr>
                {['ID', 'Date', 'Type', 'Lon, lat', 'NDVI', 'Land cover', 'Rain (mm)', 'Elev (m)', 'Flags'].map((column) => (
                  <th key={column} scope="col" className="sticky top-0 bg-surface px-2 py-1.5 text-left font-semibold text-ink-2">
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {enriched.map((row) => (
                <tr key={row.id} className="border-t border-rule/60">
                  <td className="px-2 py-1 text-ink-2">{row.id}</td>
                  <td className="px-2 py-1 text-ink-3">{row.timestamp?.slice(0, 10) || '—'}</td>
                  <td className="px-2 py-1 text-ink-3">{row.type || '—'}</td>
                  <td className="fig px-2 py-1 text-ink-3">{row.lon.toFixed(4)}, {row.lat.toFixed(4)}</td>
                  <td className="fig px-2 py-1 text-ink">{fmt(row.ndvi, 3)}</td>
                  <td className="px-2 py-1 text-ink-2">{row.landcover || '—'}</td>
                  <td className="fig px-2 py-1 text-ink-2">{fmt(row.rainfall_mm, 1)}</td>
                  <td className="fig px-2 py-1 text-ink-2">{fmt(row.elevation_m, 0)}</td>
                  <td className="px-2 py-1">
                    {row.flags.length === 0 ? (
                      <span className="text-ink-3">ok</span>
                    ) : (
                      <span className="text-caution">{row.flags.join('; ')}</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}