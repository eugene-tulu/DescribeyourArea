import type { MetadataRoute } from 'next';
import { GUIDES } from '@/lib/library';
import { SITE_URL } from '@/lib/seo';

export default function sitemap(): MetadataRoute.Sitemap {
  const core: Array<{ path: string; priority: number; changeFrequency: MetadataRoute.Sitemap[number]['changeFrequency'] }> = [
    { path: '/', priority: 1, changeFrequency: 'weekly' },
    { path: '/sample', priority: 0.9, changeFrequency: 'monthly' },
    { path: '/pricing', priority: 0.9, changeFrequency: 'monthly' },
    { path: '/pitch', priority: 0.7, changeFrequency: 'monthly' },
    { path: '/library', priority: 0.9, changeFrequency: 'weekly' },
    { path: '/methodology', priority: 0.8, changeFrequency: 'monthly' },
    { path: '/sources', priority: 0.7, changeFrequency: 'monthly' },
    { path: '/faq', priority: 0.7, changeFrequency: 'monthly' },
    { path: '/glossary', priority: 0.6, changeFrequency: 'monthly' },
    { path: '/about', priority: 0.6, changeFrequency: 'monthly' },
    { path: '/contact', priority: 0.5, changeFrequency: 'yearly' },
    { path: '/privacy', priority: 0.2, changeFrequency: 'yearly' },
    { path: '/terms', priority: 0.2, changeFrequency: 'yearly' },
  ];
  return [
    ...core.map((page) => ({
      url: `${SITE_URL}${page.path}`,
      lastModified: new Date('2026-12-21'),
      changeFrequency: page.changeFrequency,
      priority: page.priority,
    })),
    ...GUIDES.map((guide) => ({
      url: `${SITE_URL}/library/${guide.slug}`,
      lastModified: new Date(guide.dateModified),
      changeFrequency: 'monthly' as const,
      priority: 0.7,
    })),
  ];
}
