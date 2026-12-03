import { redirect } from 'next/navigation';

/** A stable public URL for the sample baseline.
 *
 * Marketing copy and shared links pointed at a stored project id. That id is a
 * database key, not a product address: it is unreadable, and it breaks the page
 * the moment the sample is re-seeded. /sample is the address; the id lives here,
 * where changing it is a one-line deploy rather than a copy edit across the site.
 */
const SAMPLE_PROJECT_ID = process.env.NEXT_PUBLIC_SAMPLE_PROJECT_ID || '90cc189147f16d63';

export default function SamplePage() {
  redirect(`/d/${SAMPLE_PROJECT_ID}`);
}
