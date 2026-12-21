import { ImageResponse } from 'next/og';

export const runtime = 'nodejs';

function clip(value: string | null, fallback: string, max: number) {
  const text = (value || fallback).trim().slice(0, max);
  return text || fallback;
}

export function GET(request: Request) {
  const url = new URL(request.url);
  const kicker = clip(url.searchParams.get('kicker'), 'GeoContextualize', 48);
  const title = clip(url.searchParams.get('title'), 'Reviewer-ready baseline evidence', 140);
  const variant = url.searchParams.get('variant') || 'default';
  const accent = variant === 'library' ? '#1E4A31' : variant === 'home' ? '#1E4A31' : '#1E4A31';

  return new ImageResponse(
    (
      <div
        style={{
          width: '100%',
          height: '100%',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          padding: '68px 76px',
          background: '#F4F0E6',
          color: '#1A211D',
          fontFamily: 'Georgia, "Times New Roman", serif',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
          <div style={{ width: 20, height: 20, borderRadius: 999, background: accent }} />
          <div style={{ fontSize: 26, letterSpacing: '0.16em', textTransform: 'uppercase', fontFamily: 'Helvetica, Arial, sans-serif', color: accent }}>
            {kicker}
          </div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
          <div style={{ fontSize: title.length > 70 ? 62 : 78, lineHeight: 1.03, letterSpacing: '-0.02em', maxWidth: 1020 }}>
            {title}
          </div>
          <div style={{ width: 120, height: 4, background: accent }} />
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', fontFamily: 'Helvetica, Arial, sans-serif', fontSize: 24, color: '#55605A' }}>
          <span>GeoContextualize · geocontextualize.tech</span>
          <span>Evidence, not a verdict.</span>
        </div>
      </div>
    ),
    { width: 1200, height: 630 },
  );
}
