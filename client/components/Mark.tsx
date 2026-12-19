/* The mark: a 2x2 sampling grid with one cell already read.
   Four cells from the raster; the lit cell is the sample that became evidence. */
export function Mark({ size = 18, className }: { size?: number; className?: string }) {
  const cell = size / 3.1;
  const gap = size / 12;
  return (
    <svg
      width={size}
      height={size}
      viewBox={`0 0 ${size} ${size}`}
      fill="none"
      aria-hidden
      className={className}
    >
      <rect x={0} y={0} width={cell} height={cell} fill="var(--signal)" />
      <rect x={cell + gap} y={0} width={cell} height={cell} fill="var(--signal)" opacity={0.22} />
      <rect x={0} y={cell + gap} width={cell} height={cell} fill="var(--signal)" opacity={0.22} />
      <rect x={cell + gap} y={cell + gap} width={cell} height={cell} fill="var(--signal)" opacity={0.1} />
    </svg>
  );
}

export function Wordmark({ className }: { className?: string }) {
  return (
    <span className={`inline-flex items-baseline gap-2.5 ${className ?? ''}`}>
      <Mark size={17} />
      <span className="serif text-[1.35rem] leading-none tracking-[-0.02em] text-ink">GeoContextualize</span>
    </span>
  );
}
