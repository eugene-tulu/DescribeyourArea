'use client';

import { useCallback, useEffect, useState } from 'react';
import Image from 'next/image';
import Link from 'next/link';
import {
  ArrowLeft, ArrowRight, Check, Download, Pause, Play,
} from 'lucide-react';
import { SAMPLES } from '@/lib/samples';

const AUTOPLAY_MS = 14000;

export function SampleSlideshow() {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [paused, setPaused] = useState(false);
  const sample = SAMPLES[index];

  const go = useCallback((next: number) => {
    setIndex((next + SAMPLES.length) % SAMPLES.length);
  }, []);

  useEffect(() => {
    if (!playing || paused) return;
    const timer = window.setInterval(() => {
      setIndex((current) => (current + 1) % SAMPLES.length);
    }, AUTOPLAY_MS);
    return () => window.clearInterval(timer);
  }, [playing, paused]);

  useEffect(() => {
    const site = new URLSearchParams(window.location.search).get('site');
    if (site) {
      const found = SAMPLES.findIndex((item) => item.id === site);
      if (found >= 0) setIndex(found);
    }
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'ArrowRight') go(index + 1);
      if (event.key === 'ArrowLeft') go(index - 1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [go, index]);

  return (
    <div
      className="min-w-0"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onFocusCapture={() => setPaused(true)}
      onBlurCapture={() => setPaused(false)}
    >
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-rule pb-4">
        <div role="tablist" aria-label="Sample landscapes" className="flex flex-wrap gap-2">
          {SAMPLES.map((item, itemIndex) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={itemIndex === index}
              onClick={() => go(itemIndex)}
              className={`rounded-full border px-4 py-2 font-mono text-[0.6875rem] uppercase tracking-[0.08em] transition ${
                itemIndex === index
                  ? 'border-signal bg-signal text-[#FFFFFF]'
                  : 'border-rule bg-surface text-ink-2 hover:border-line-2 hover:text-ink'
              }`}
            >
              {item.tab}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setPlaying((value) => !value)}
            className="btn btn-quiet h-8 px-2.5 text-[0.75rem]"
            aria-label={playing ? 'Pause slideshow' : 'Play slideshow'}
          >
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <button type="button" onClick={() => go(index - 1)} aria-label="Previous sample" className="btn btn-ghost h-8 w-8 px-0">
            <ArrowLeft className="h-4 w-4" />
          </button>
          <span className="fig text-[0.6875rem] text-ink-3">{index + 1} / {SAMPLES.length}</span>
          <button type="button" onClick={() => go(index + 1)} aria-label="Next sample" className="btn btn-ghost h-8 w-8 px-0">
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="mt-3 h-[2px] w-full overflow-hidden rounded-full bg-rule/50" aria-hidden>
        <div
          key={sample.id}
          className="slide-progress h-full w-full rounded-full bg-signal/70"
          style={{ animationDuration: `${AUTOPLAY_MS}ms`, animationPlayState: playing && !paused ? 'running' : 'paused' }}
        />
      </div>

      <div className="flex flex-wrap items-center gap-3 pt-5">
        <p className="label text-signal">{sample.kicker}</p>
        <span className="h-px w-6 bg-line-2" aria-hidden />
        <span className="rounded-full border border-caution/40 bg-[var(--stressed-wash)] px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-caution">
          Representative sample
        </span>
      </div>

      <div key={sample.id} className="rise">
        <div className="mt-5 grid gap-8 lg:grid-cols-[0.95fr_1.05fr] lg:items-end">
          <div className="min-w-0">
            <p className="label">Sample pack · {sample.location}</p>
            <h2 className="display display-lg mt-3 max-w-[15ch] text-ink">
              {sample.displayTitle.split(' ').slice(0, -1).join(' ')} <span className="mark">{sample.displayTitle.split(' ').slice(-1)[0]}</span>
            </h2>
            <p className="lede mt-5">{sample.tagline}</p>
            <div className="mt-6 flex flex-wrap gap-2">
              <a href={sample.downloads.pdf} target="_blank" rel="noreferrer" className="btn btn-primary h-10 px-4 text-[0.8125rem] font-semibold">
                <Download className="h-4 w-4" /> Download PDF
              </a>
              <a href={sample.downloads.csv} download className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">CSV series</a>
              <a href={sample.downloads.json} download className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">JSON reading</a>
              <a href={sample.downloads.manifest} download className="btn btn-ghost h-10 px-4 text-[0.8125rem] font-semibold">Manifest</a>
            </div>
            <div className="mt-6 grid grid-cols-3 gap-px overflow-hidden rounded-2xl border border-rule bg-rule">
              {[
                ['Window', sample.windowShort],
                ['Area', sample.area],
                ['Location', sample.location.split(',').slice(-1)[0].trim()],
              ].map(([label, value]) => (
                <div key={label} className="min-w-0 bg-surface px-3 py-3 sm:px-4">
                  <p className="label">{label}</p>
                  <p className="fig mt-1 break-words text-[0.6875rem] leading-snug text-ink sm:text-[0.75rem]">{value}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="relative min-w-0">
            <div className="relative overflow-hidden rounded-[24px] border border-rule bg-void shadow-[0_34px_70px_-50px_rgba(26,33,29,0.55)]">
              <div className="relative aspect-[16/10] w-full">
                <Image
                  src={`/samples/${sample.id}-map.webp`}
                  alt={`Representative land-cover map for ${sample.location}`}
                  fill
                  sizes="(max-width: 1024px) 100vw, 620px"
                  className="object-cover transition duration-700 hover:scale-[1.025]"
                  priority={index === 0}
                />
              </div>
              <div className="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-end gap-2 p-4">
                <span className="rounded-full border border-[#F4F0E6]/25 bg-[#14271d]/70 px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-[#F4F0E6] backdrop-blur">
                  {sample.id === 'eastern-cape' ? 'Representative map · Eastern Cape' : `Representative map · ${sample.tab.split('·')[0].trim()}`}
                </span>
              </div>
            </div>
            <div className="absolute -bottom-4 left-5 hidden items-center gap-2 rounded-full border border-rule bg-void px-3 py-1.5 font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-2 shadow-[0_16px_28px_-20px_rgba(26,33,29,0.55)] sm:flex">
              <span className="h-1.5 w-1.5 rounded-full bg-signal" /> Representative land-cover mosaic · not a survey tile
            </div>
          </div>
        </div>

        <p className="mt-8 max-w-[80ch] border-l-2 border-signal pl-4 text-[1rem] leading-relaxed text-ink-2">
          {sample.topLine}
        </p>

        <section className="mt-10 grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-rule bg-rule md:grid-cols-3 xl:grid-cols-6">
          {sample.figures.map((figure) => (
            <div key={figure.label} className="min-w-0 bg-surface px-4 py-5">
              <p className="label">{figure.label}</p>
              <p className="fig mt-2 break-words text-[1.15rem] leading-tight text-ink">{figure.value}</p>
              <p className="mt-2 text-[0.6875rem] leading-relaxed text-ink-3">{figure.note}</p>
            </div>
          ))}
        </section>

        <div className="mt-10 grid gap-x-12 border-t-2 border-line-2 md:grid-cols-2">
          {sample.findings.map((finding) => (
            <article key={finding.n} className="grid grid-cols-[2.5rem_1fr] gap-4 border-b border-rule py-6">
              <span className="fig pt-0.5 text-[0.8rem] text-signal">{finding.n}</span>
              <div className="min-w-0">
                <h3 className="serif text-[1.65rem] leading-none tracking-[-0.015em] text-ink">{finding.title}</h3>
                <p className="mt-3 text-[0.9375rem] leading-relaxed text-ink-2">{finding.body}</p>
              </div>
            </article>
          ))}
        </div>

        <section className="mt-10">
          <p className="label">Evidence register</p>
          <h3 className="display display-sm mt-2 max-w-[18ch] text-ink">
            Every figure carries its <span className="mark">limits.</span>
          </h3>
          <div className="mt-6 max-w-full overflow-x-auto rounded-2xl border border-rule">
            <table className="w-full min-w-[920px] border-collapse text-left">
              <thead className="bg-surface">
                <tr>
                  {['Dataset', 'Answers', 'Source & resolution', 'Date', 'Confidence', 'Limit'].map((heading) => (
                    <th key={heading} scope="col" className="label border-b border-rule px-4 py-3">{heading}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {sample.evidence.map((row) => (
                  <tr key={row.dataset} className="border-b border-rule/70 last:border-b-0">
                    <th scope="row" className="px-4 py-4 text-left text-[0.8125rem] font-semibold text-ink">{row.dataset}</th>
                    <td className="px-4 py-4 text-[0.8125rem] text-ink-2">{row.answers}</td>
                    <td className="px-4 py-4 text-[0.8125rem] text-ink-2">{row.source}</td>
                    <td className="fig px-4 py-4 text-[0.75rem] text-ink-3">{row.when}</td>
                    <td className="px-4 py-4">
                      <span className={`status ${row.confidence === 'High' ? 'status-observed' : row.confidence === 'Unconfirmed' ? 'status-unconfirmed' : 'status-modelled'}`}>
                        {row.confidence}
                      </span>
                    </td>
                    <td className="px-4 py-4 text-[0.8125rem] leading-relaxed text-ink-2">{row.limit}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="mt-10 grid gap-5 lg:grid-cols-[0.9fr_1.1fr]">
          <div className="rounded-2xl border border-caution/30 bg-[var(--stressed-wash)] px-5 py-5">
            <p className="label text-caution">What is missing in this sample</p>
            <ul className="mt-3 space-y-2.5">
              {sample.whatsMissing.map((line) => (
                <li key={line} className="flex items-start gap-2.5 text-[0.875rem] leading-relaxed text-ink-2">
                  <span aria-hidden className="mt-[0.55rem] h-1 w-1 shrink-0 rounded-full bg-caution" />
                  {line}
                </li>
              ))}
            </ul>
          </div>
          <div className="rounded-2xl border border-rule bg-void p-5">
            <div className="flex items-center justify-between gap-3 border-b border-rule pb-3">
              <p className="label">Evidence manifest · excerpt</p>
              <span className="font-mono text-[0.625rem] uppercase tracking-[0.1em] text-ink-3">JSON</span>
            </div>
            <pre className="mt-4 overflow-x-auto font-mono text-[0.75rem] leading-[1.7] text-ink-2">{JSON.stringify(sample.manifest, null, 2)}</pre>
            <a href={sample.downloads.manifest} download className="link mt-3 inline-block text-[0.8125rem]">Download full manifest</a>
          </div>
        </section>

        <div className="mt-8 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rule bg-surface px-5 py-4">
          <p className="text-[0.8125rem] leading-relaxed text-ink-2">
            <Check className="mr-2 inline h-4 w-4 text-signal" aria-hidden />
            One evidence format, three landscapes. Every sample is a representative pack; the live product reads the actual datasets for your boundary and window.
          </p>
          <div className="flex flex-wrap gap-2">
            <Link href="/app" className="btn btn-primary h-9 px-4 text-[0.8125rem] font-semibold">Read your own boundary</Link>
            <Link href="/pitch" className="btn btn-ghost h-9 px-4 text-[0.8125rem] font-semibold">Pitch this pack</Link>
          </div>
        </div>
      </div>
    </div>
  );
}
