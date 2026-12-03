/* The mark: a 2x2 sampling grid with one cell read.

   It is the raster. Every number this product reports came from a grid of cells
   that were sampled, and this is four of them with one already read. It is also
   the reason the accent is allowed exactly one appearance here: the lit cell is
   the only saturated thing in the top-left corner of the page, which is what
   makes it read as a mark rather than as decoration.

   Drawn as geometry rather than set as a glyph so it is pixel-exact at 14px and
   does not depend on a font being loaded first. */
export function Mark({ size = 18, className }: { size?: number; className?: string }) {
  const cell = size / 3.25;
  const gap = size / 13;
  return (
    <svg
      width={size}
      height={size}
      viewBox={`0 0 ${size} ${size}`}
      fill="none"
      aria-hidden
      className={className}
    >
      <rect x={0} y={0} width={cell} height={cell} rx={cell * 0.22} fill="var(--signal)" />
      <rect
        x={cell + gap}
        y={0}
        width={cell}
        height={cell}
        rx={cell * 0.22}
        fill="var(--signal)"
        opacity={0.22}
      />
      <rect
        x={0}
        y={cell + gap}
        width={cell}
        height={cell}
        rx={cell * 0.22}
        fill="var(--signal)"
        opacity={0.22}
      />
      <rect
        x={cell + gap}
        y={cell + gap}
        width={cell}
        height={cell}
        rx={cell * 0.22}
        fill="var(--signal)"
        opacity={0.12}
      />
    </svg>
  );
}

/* Keep the wordmark in the same sans-serif as the interface. The mark and the
   accent both come from the design tokens, so the logo cannot drift from the
   accent the rest of the page is built on. */
import { Globe } from 'lucide-react';

export function Wordmark({ className }: { className?: string }) {
  return (
    <span className={`flex items-center gap-3 ${className ?? ''}`}>
      <Globe aria-hidden="true" className="h-9 w-9 shrink-0 text-signal" />
      <span className="text-2xl font-semibold leading-none tracking-tight text-ink">
        Geo<span className="text-signal">Contextualize</span>
      </span>
    </span>
  );
}
