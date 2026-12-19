'use client';

import { useId } from 'react';

interface SparkBarsProps {
  values: number[];
  height?: number;
  width?: number;
  className?: string;
  tone?: string;
}

export function SparkBars({ values, height = 30, width = 96, className, tone = 'var(--signal)' }: SparkBarsProps) {
  if (!values.length) return null;
  const max = Math.max(...values, 1);
  const gap = 1.4;
  const barWidth = Math.max(1.5, (width - gap * (values.length - 1)) / values.length);
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className={className} style={{ width: '100%', height }} role="img" aria-label="Monthly rainfall bars">
      {values.map((value, index) => {
        const h = Math.max(2, (value / max) * (height - 2));
        return (
          <rect
            key={index}
            x={index * (barWidth + gap)}
            y={height - h}
            width={barWidth}
            height={h}
            rx={Math.min(1.4, barWidth / 2)}
            fill={tone}
            opacity={0.35 + 0.55 * (value / max)}
          />
        );
      })}
    </svg>
  );
}

interface SparkLineProps {
  values: number[];
  height?: number;
  width?: number;
  className?: string;
  tone?: string;
  fill?: string;
}

export function SparkLine({ values, height = 34, width = 120, className, tone = 'var(--signal)' }: SparkLineProps) {
  const gradientId = useId().replace(/:/g, '');
  if (values.length < 2) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const points = values.map((value, index) => {
    const x = (index / (values.length - 1)) * (width - 2) + 1;
    const y = height - 2 - ((value - min) / span) * (height - 6);
    return [x, y] as const;
  });
  let line = `M${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)}`;
  for (let index = 1; index < points.length; index += 1) {
    const previous = points[index - 1];
    const current = points[index];
    const midX = (previous[0] + current[0]) / 2;
    line += ` C${midX.toFixed(1)} ${previous[1].toFixed(1)}, ${midX.toFixed(1)} ${current[1].toFixed(1)}, ${current[0].toFixed(1)} ${current[1].toFixed(1)}`;
  }
  const area = `${line} L${width - 1} ${height} L1 ${height} Z`;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className={className} style={{ width: '100%', height }} role="img" aria-label="Trend line">
      <defs>
        <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={tone} stopOpacity="0.26" />
          <stop offset="100%" stopColor={tone} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={area} fill={`url(#${gradientId})`} />
      <path d={line} fill="none" stroke={tone} strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" />
      <circle cx={points[points.length - 1][0]} cy={points[points.length - 1][1]} r={2.4} fill={tone} />
    </svg>
  );
}

export interface StackSegment {
  label: string;
  value: number;
  color: string;
}

export function StackedBar({ segments, height = 7, className }: { segments: StackSegment[]; height?: number; className?: string }) {
  const total = segments.reduce((sum, segment) => sum + segment.value, 0) || 1;
  if (!segments.length) return <div className={className} style={{ height }} />;
  return (
    <div className={`flex w-full overflow-hidden rounded-full bg-rule/50 ${className ?? ''}`} style={{ height }} role="img" aria-label="Land-cover composition">
      {segments.map((segment) => (
        <span
          key={segment.label}
          title={`${segment.label} · ${segment.value.toFixed(1)}%`}
          style={{ width: `${(segment.value / total) * 100}%`, backgroundColor: segment.color }}
        />
      ))}
    </div>
  );
}

export function ScoreBar({ value, className }: { value: number; className?: string }) {
  const clamped = Math.max(0, Math.min(100, value));
  return (
    <div className={`h-1.5 w-full overflow-hidden rounded-full bg-signal/10 ${className ?? ''}`}>
      <div
        className="h-full rounded-full bg-signal transition-[width] duration-700"
        style={{ width: `${clamped}%` }}
      />
    </div>
  );
}

export function ScoreRing({ value, size = 64, label }: { value: number; size?: number; label?: string }) {
  const clamped = Math.max(0, Math.min(100, value));
  const radius = (size - 8) / 2;
  const circumference = 2 * Math.PI * radius;
  const targetOffset = circumference * (1 - clamped / 100);
  return (
    <div className="relative inline-flex shrink-0 items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden>
        <circle cx={size / 2} cy={size / 2} r={radius} fill="none" stroke="rgba(30,74,49,0.12)" strokeWidth={5} />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="var(--signal)"
          strokeWidth={5}
          strokeLinecap="round"
          strokeDasharray={circumference}
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
          style={{
            ['--ring-c' as string]: circumference,
            ['--ring-target' as string]: targetOffset,
            strokeDashoffset: targetOffset,
            animation: 'ring-draw 1.1s var(--ease) both',
          } as React.CSSProperties}
        />
      </svg>
      <span className="fig absolute text-[0.8125rem] font-medium text-ink">{label ?? Math.round(clamped)}</span>
    </div>
  );
}
