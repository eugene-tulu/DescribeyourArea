import type { MetadataRoute } from 'next';
import { SITE_URL } from '@/lib/seo';

const DISALLOW = ['/app', '/workspace', '/d/', '/portfolio', '/home', '/api/', '/og'];
const PUBLIC_CRAWLERS = [
  'Googlebot',
  'Bingbot',
  'OAI-SearchBot',
  'GPTBot',
  'ClaudeBot',
  'Claude-SearchBot',
  'PerplexityBot',
  'Applebot',
  'Applebot-Extended',
  'Google-Extended',
  'CCBot',
];

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      { userAgent: '*', allow: '/', disallow: DISALLOW },
      { userAgent: PUBLIC_CRAWLERS, allow: '/', disallow: DISALLOW },
    ],
    sitemap: `${SITE_URL}/sitemap.xml`,
    host: SITE_URL,
  };
}
