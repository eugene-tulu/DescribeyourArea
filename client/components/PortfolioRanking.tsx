'use client';

import { useMemo, useState } from 'react';
import Link from 'next/link';
import { ArrowUpRight, Download, Info } from 'lucide-react';
import { SiteGlyph } from '@/components/SiteGlyph';
import { ScoreRing, SparkBars, StackedBar } from '@/components/MiniCharts';
import {
  landcoverSegments, rankedProjects, type PortfolioSort, type WorkspaceProject,
} from '@/lib/portfolio';
import { formatArea, formatNumber } from '@/lib/studio';

interface PortfolioRankingProps {
  projects: WorkspaceProject[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onOpenReviewer: (project: WorkspaceProject) => void;
  readingHref: (project: WorkspaceProject) => string;
  onExport: () => void;
}

const SORTS: Array<{ id: PortfolioSort; label: string; title: string }> = [
  { id: 'readiness', label: 'Readiness', title: 'Evidence readiness score' },
  { id: 'change', label: 'Change', title: 'Land-cover change percentage' },
  { id: 'area', label: 'Area', title: 'Outline area' },
  { id: 'rain', label: 'Rain anomaly', title: 'Absolute rainfall anomaly versus stated normal' },
  { id: 'name', label: 'Name', title: 'Site name' },
];

const STATUS_TONE: Record<string, string> = {
  needs_review: 'bg-caution/10 text-caution',
  resolved: 'bg-signal/10 text-signal',
  clear: 'bg-void/60 text-ink-3',
};

export function PortfolioRanking({
  projects, selectedId, onSelect, onOpenReviewer, readingHref, onExport,
}: PortfolioRankingProps) {
  const [sort, setSort] = useState<PortfolioSort>('readiness');
  const [showFormula, setShowFormula] = useState(false);
  const rows = useMemo(() => rankedProjects(projects, sort), [projects, sort]);
  if (!projects.length) return null;

  const readCount = projects.filter((project) => Boolean(project.last_summary && Object.keys(project.last_summary).length)).length;
  const avgReadiness = Math.round(rows.reduce((sum, row) => sum + row.readiness.score, 0) / rows.length);
  const missingField = rows.filter((row) => row.metrics.hasReading && row.metrics.fieldCount === 0).length;
  const strongest = [...rows].sort((a, b) => b.readiness.score - a.readiness.score)[0];
  const biggestChange = rows
    .filter((row) => row.metrics.changePct != null)
    .sort((a, b) => (b.metrics.changePct ?? 0) - (a.metrics.changePct ?? 0))[0];
  const activeSort = SORTS.find((entry) => entry.id === sort) ?? SORTS[0];

  return (
    <section aria-label="Portfolio view" className="mt-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="label text-signal">Portfolio view</p>
          <h2 className="display display-sm mt-2 text-ink">
            Every site on one page, <span className="mark">ranked by what is ready.</span>
          </h2>
          <p className="mt-2 max-w-[66ch] text-[0.875rem] leading-relaxed text-ink-2">
            Compare evidence readiness, land-cover change and rainfall at a glance. Readiness is a
            workflow screen — sources, confidence, field data and review state — not a score of
            ecological value.
          </p>
        </div>
        <div className="flex max-w-full flex-wrap items-center gap-2">
          <div role="group" aria-label="Sort sites" className="segmented max-w-full overflow-x-auto">
            {SORTS.map((entry) => (
              <button
                key={entry.id}
                type="button"
                title={entry.title}
                aria-pressed={sort === entry.id}
                onClick={() => setSort(entry.id)}
                className="segmented-item"
              >
                {entry.label}
              </button>
            ))}
          </div>
          <button type="button" onClick={onExport} className="btn btn-ghost h-9 px-3 text-[0.75rem]">
            <Download className="h-3.5 w-3.5" /> Export CSV
          </button>
        </div>
      </div>

      <div className="mt-5 grid gap-px overflow-hidden rounded-2xl border border-rule bg-rule sm:grid-cols-2 lg:grid-cols-4">
        <div className="flex items-center gap-4 bg-surface px-5 py-4">
          <ScoreRing value={avgReadiness} size={58} />
          <div className="min-w-0">
            <p className="label">Average readiness</p>
            <p className="mt-1 text-[0.8125rem] leading-snug text-ink-2">
              {strongest ? `Top site: ${strongest.project.name}` : 'Add a site to start'}
            </p>
          </div>
        </div>
        <div className="bg-surface px-5 py-4">
          <p className="label">Sites read</p>
          <p className="fig mt-2 text-[1.5rem] leading-none text-ink">{readCount} <span className="font-sans text-[0.8125rem] text-ink-3">/ {projects.length}</span></p>
          <p className="mt-1 text-[0.75rem] text-ink-3">with a source-traced snapshot</p>
        </div>
        <div className="bg-surface px-5 py-4">
          <p className="label">Field-data gaps</p>
          <p className="fig mt-2 text-[1.5rem] leading-none text-ink">{missingField}</p>
          <p className="mt-1 text-[0.75rem] text-ink-3">read sites with no observations attached</p>
        </div>
        <div className="bg-surface px-5 py-4">
          <p className="label">Largest mapped change</p>
          <p className="fig mt-2 text-[1.5rem] leading-none text-ink">
            {biggestChange?.metrics.changePct != null ? `${formatNumber(biggestChange.metrics.changePct, 1)}%` : '—'}
          </p>
          <p className="mt-1 truncate text-[0.75rem] text-ink-3">
            {biggestChange ? biggestChange.project.name : 'no change table yet'}
          </p>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
        <p className="label text-ink-3">Ranked by {activeSort.label.toLowerCase()} · {rows.length} site{rows.length === 1 ? '' : 's'}</p>
        <button
          type="button"
          onClick={() => setShowFormula((value) => !value)}
          className="inline-flex items-center gap-1.5 text-[0.75rem] text-ink-3 underline decoration-line-2 underline-offset-4 hover:text-ink"
        >
          <Info className="h-3.5 w-3.5" /> How readiness is built
        </button>
      </div>
      {showFormula && (
        <div className="mt-3 grid gap-px overflow-hidden rounded-xl border border-rule bg-rule text-[0.75rem] sm:grid-cols-4">
          {[
            ['Sources read', '40 pts', 'Elevation, land cover, history, NDVI and rainfall present.'],
            ['Confidence grades', '40 pts', 'High 10 · medium 6 · low 2 for the four core sources.'],
            ['Field observations', '10 pts', '5 pts for at least one; 10 pts for five or more.'],
            ['Review state', '10 pts', 'Read and clear 10 · resolved 8 · needs review 3 · draft 0.'],
          ].map(([label, points, detail]) => (
            <div key={label} className="bg-surface px-4 py-3">
              <p className="flex items-baseline justify-between gap-2 text-ink"><span className="font-semibold">{label}</span><span className="fig text-[0.6875rem] text-signal">{points}</span></p>
              <p className="mt-1 leading-relaxed text-ink-3">{detail}</p>
            </div>
          ))}
        </div>
      )}

      <div className="mt-4 overflow-hidden rounded-2xl border border-rule bg-surface">
        {rows.map((row) => {
          const { project, metrics, readiness } = row;
          const selected = project.id === selectedId;
          const segments = landcoverSegments(metrics.landcoverClasses);
          const statusLabel = !metrics.hasReading ? 'Not read yet' : project.review_status === 'needs_review' ? 'Needs review' : project.review_status === 'resolved' ? 'Resolved' : 'Clear';
          const statusTone = !metrics.hasReading ? 'bg-void/60 text-ink-3' : STATUS_TONE[project.review_status ?? 'clear'] ?? STATUS_TONE.clear;
          const rainTone = metrics.rainAnomalyPct == null ? '' : metrics.rainAnomalyPct > 20 ? 'text-caution' : metrics.rainAnomalyPct < -20 ? 'text-caution' : 'text-ink-2';
          return (
            <article
              key={project.id}
              onClick={() => onSelect(project.id)}
              className={`relative grid cursor-pointer gap-4 border-b border-rule/70 px-4 py-4 transition last:border-b-0 sm:px-5 lg:grid-cols-[2.2rem_7rem_minmax(0,1.35fr)_minmax(0,0.85fr)_minmax(0,0.85fr)_6.2rem_8.6rem] lg:items-center ${selected ? 'bg-signal/[0.045]' : 'hover:bg-void/40'}`}
            >
              {selected && <span aria-hidden className="absolute inset-y-0 left-0 w-[3px] bg-signal" />}
              <div className="flex items-center gap-3 lg:block">
                <span className="serif text-[1.55rem] leading-none text-ink/45">{String(row.rank).padStart(2, '0')}</span>
                <span className={`inline-flex rounded-full px-2.5 py-0.5 text-[0.625rem] uppercase tracking-[0.08em] lg:hidden ${statusTone}`}>{statusLabel}</span>
              </div>

              <button
                type="button"
                onClick={(event) => { event.stopPropagation(); onSelect(project.id); }}
                className={`block h-[64px] w-[112px] overflow-hidden rounded-lg border text-left transition lg:h-[74px] lg:w-full ${selected ? 'border-signal ring-2 ring-signal/20' : 'border-rule/80 hover:border-line-2'}`}
                aria-label={`Select ${project.name}`}
              >
                <SiteGlyph project={project} className="h-full w-full" rounded="rounded-lg" />
              </button>

              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className={`truncate text-[0.9375rem] font-semibold tracking-[-0.01em] ${selected ? 'text-signal' : 'text-ink'}`}>{project.name}</h3>
                  <span className={`hidden rounded-full px-2 py-0.5 text-[0.625rem] uppercase tracking-[0.08em] lg:inline-flex ${statusTone}`}>{statusLabel}</span>
                </div>
                <p className="mt-1 truncate text-[0.75rem] text-ink-3">
                  {project.portfolio} · {formatArea(metrics.areaKm2)}{project.version ? ` · v${project.version}` : ''}
                </p>
                <div className="mt-2 flex items-center gap-2">
                  <div className="min-w-0 flex-1 max-w-[190px]"><StackedBar segments={segments} height={6} /></div>
                  <span className="truncate text-[0.6875rem] text-ink-3">
                    {metrics.dominantClass ? `${metrics.dominantClass}${metrics.dominantPct != null ? ` ${formatNumber(metrics.dominantPct, 0)}%` : ''}` : 'No land-cover reading'}
                  </span>
                </div>
              </div>

              <div className="grid min-w-0 grid-cols-2 gap-3 sm:grid-cols-3 lg:contents">
                <div className="min-w-0">
                  <p className="label text-ink-3">Rainfall</p>
                  <div className="mt-1 h-[26px] w-[86px]"><SparkBars values={metrics.rainValues} height={26} width={86} /></div>
                  <p className={`fig mt-0.5 text-[0.6875rem] ${rainTone}`}>
                    {metrics.rainMonths > 0
                      ? `${formatNumber(metrics.rainTotal, 0)} mm${metrics.rainAnomalyPct != null ? ` · ${metrics.rainAnomalyPct > 0 ? '+' : ''}${formatNumber(metrics.rainAnomalyPct, 1)}%` : ''}`
                      : 'not read yet'}
                  </p>
                </div>
                <div className="min-w-0">
                  <p className="label text-ink-3">Change · NDVI</p>
                  <p className="fig mt-1 text-[0.9375rem] text-ink">
                    {metrics.changePct != null ? `${formatNumber(metrics.changePct, 1)}%` : '—'}
                  </p>
                  <p className="fig mt-0.5 text-[0.6875rem] text-ink-3">
                    NDVI {metrics.ndviMean != null ? formatNumber(metrics.ndviMean, 2) : '—'}{metrics.ndviAnomalyPct != null ? ` · ${metrics.ndviAnomalyPct > 0 ? '+' : ''}${formatNumber(metrics.ndviAnomalyPct, 1)}%` : ''}
                  </p>
                </div>
                <div className="min-w-0" title={readiness.factors.map((factor) => `${factor.label}: ${factor.points}/${factor.max} — ${factor.detail}`).join('\n')}>
                  <p className="label text-ink-3">Readiness</p>
                  <div className="mt-1 flex items-center gap-2.5">
                    <ScoreRing value={readiness.score} size={42} />
                    <div className="min-w-0">
                      <p className="text-[0.8125rem] font-semibold text-ink">{readiness.grade}</p>
                      <p className="whitespace-nowrap text-[0.6875rem] text-ink-3">{readiness.factors.filter((factor) => factor.points === factor.max).length}/4 max</p>
                    </div>
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 lg:flex-col lg:items-stretch">
                {project.project_id ? (
                  <Link
                    href={`/d/${project.project_id}`}
                    onClick={(event) => event.stopPropagation()}
                    className="btn btn-ghost h-8 px-3 text-[0.75rem]"
                  >
                    Reviewer page
                  </Link>
                ) : (
                  <button
                    type="button"
                    onClick={(event) => { event.stopPropagation(); onOpenReviewer(project); }}
                    className="btn btn-ghost h-8 px-3 text-[0.75rem]"
                  >
                    Reviewer page
                  </button>
                )}
                <Link
                  href={readingHref(project)}
                  onClick={(event) => event.stopPropagation()}
                  className={`btn h-8 px-3 text-[0.75rem] ${selected ? 'btn-primary' : 'btn-quiet border border-rule'}`}
                >
                  Open reading <ArrowUpRight className="h-3.5 w-3.5" />
                </Link>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
