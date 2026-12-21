const NOT_FOR = [
  'You have no active deadline or reviewer — wait until a decision depends on the evidence.',
  'You need certification, legal advice or independent assurance. We are not a VVB, certification body or law firm.',
  'You need carbon, biodiversity or soil quantification, or an impact/additionality determination.',
  'You need site-level microclimate from a 20–28 km weather grid.',
  'You want a generic map or weather-catalog viewer rather than a boundary-specific evidence record.',
  'You want a PDF without attaching field data or sharing a boundary.',
];

export function NotForBlock({ className = '' }: { className?: string }) {
  return (
    <section className={`border-b border-rule bg-surface ${className}`} aria-labelledby="not-for-heading">
      <div className="mx-auto grid max-w-[1360px] gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[0.85fr_1.15fr] lg:gap-16">
        <div>
          <p className="label text-signal">Who this is not for</p>
          <h2 id="not-for-heading" className="display display-md mt-4 max-w-[12ch] text-ink">
            A short list of <span className="mark">honest nos.</span>
          </h2>
          <p className="mt-5 max-w-[42ch] text-[0.9375rem] leading-relaxed text-ink-2">
            If your need is on this list, we would rather say so now. A baseline pack is evidence,
            not a verdict, an assessment or a certification.
          </p>
        </div>
        <ul className="border-t-2 border-line-2">
          {NOT_FOR.map((line, index) => (
            <li key={line} className="grid grid-cols-[2.25rem_1fr] gap-3 border-b border-rule py-4">
              <span className="fig pt-0.5 text-[0.7rem] text-caution">{String(index + 1).padStart(2, '0')}</span>
              <span className="text-[0.9375rem] leading-relaxed text-ink-2">{line}</span>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
