const QUESTIONS = [
  'A 20–28 km weather grid cannot tell you the rainfall on your 500-hectare reserve.',
  'A baseline pack does not prove impact, additionality or carbon/biodiversity value.',
  'We are not a VVB, a certification body or a legal opinion.',
  'A confidence grade is not a probability of approval.',
  'We can only read what your boundary, window and field data let us see.',
];

export function UncomfortableQuestions({ className = '' }: { className?: string }) {
  return (
    <section className={`border-b border-rule ${className}`} aria-labelledby="uncomfortable-heading">
      <div className="mx-auto max-w-[1360px] px-5 py-14 sm:px-8 sm:py-20">
        <div className="grid gap-8 lg:grid-cols-[0.85fr_1.15fr] lg:gap-16">
          <div>
            <p className="label">The uncomfortable questions</p>
            <h2 id="uncomfortable-heading" className="display display-md mt-4 max-w-[12ch] text-ink">
              Said plainly, <span className="mark">before you ask.</span>
            </h2>
          </div>
          <ul className="border-t-2 border-line-2">
            {QUESTIONS.map((line, index) => (
              <li key={line} className="grid grid-cols-[2.25rem_1fr] gap-3 border-b border-rule py-4">
                <span className="fig pt-0.5 text-[0.7rem] text-signal">{String(index + 1).padStart(2, '0')}</span>
                <span className="text-[1rem] leading-relaxed text-ink">{line}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
}
