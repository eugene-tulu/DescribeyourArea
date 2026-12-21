import type { Metadata } from 'next';

export const SITE_URL = 'https://geocontextualize.tech';
export const SITE_NAME = 'GeoContextualize';
export const SITE_TAGLINE = 'Reviewer-ready baseline evidence for conservation and nature finance';
export const SITE_DESCRIPTION =
  'GeoContextualize turns one boundary and one window into source-traced baseline and change evidence a reviewer can follow — what is here, what changed, how confident, what is missing — and keeps it answerable in an Evidence Room.';
export const SITE_LOGO = '/icon8.png';
export const OG_IMAGE_PATH = '/og';

export function ogImageUrl(title: string, kicker = 'GeoContextualize', variant = 'default') {
  const params = new URLSearchParams({ title, kicker, variant });
  return `${OG_IMAGE_PATH}?${params.toString()}`;
}

interface PageSeo {
  title: string;
  description: string;
  path: string;
  ogTitle?: string;
  ogDescription?: string;
  ogKicker?: string;
  ogVariant?: string;
  type?: 'website' | 'article';
  publishedTime?: string;
  modifiedTime?: string;
  noindex?: boolean;
  keywords?: string[];
}

export function pageMetadata({
  title,
  description,
  path,
  ogTitle,
  ogDescription,
  ogKicker,
  ogVariant,
  type = 'website',
  publishedTime,
  modifiedTime,
  noindex = false,
  keywords,
}: PageSeo): Metadata {
  const canonical = path === '/' ? '/' : path;
  const ogTitleText = ogTitle ?? title;
  const ogDescriptionText = ogDescription ?? description;
  const image = ogImageUrl(ogTitleText, ogKicker ?? 'GeoContextualize', ogVariant ?? (path === '/' ? 'home' : 'default'));
  const imageAlt = `${ogTitleText} — ${SITE_NAME}`;
  return {
    title,
    description,
    keywords,
    alternates: { canonical },
    robots: noindex ? { index: false, follow: false } : { index: true, follow: true },
    openGraph: {
      type,
      url: canonical,
      siteName: SITE_NAME,
      locale: 'en_GB',
      title: ogTitleText,
      description: ogDescriptionText,
      images: [{ url: image, width: 1200, height: 630, alt: imageAlt }],
      ...(type === 'article' ? { publishedTime, modifiedTime } : {}),
    },
    twitter: {
      card: 'summary_large_image',
      title: ogTitleText,
      description: ogDescriptionText,
      images: [{ url: image, alt: imageAlt }],
    },
  };
}

export function absoluteUrl(path: string) {
  return path.startsWith('http') ? path : `${SITE_URL}${path.startsWith('/') ? '' : '/'}${path}`;
}

export const ORGANIZATION_JSON_LD = {
  '@context': 'https://schema.org',
  '@type': 'Organization',
  '@id': `${SITE_URL}/#organization`,
  name: SITE_NAME,
  url: SITE_URL,
  logo: absoluteUrl(SITE_LOGO),
  description: SITE_DESCRIPTION,
  contactPoint: {
    '@type': 'ContactPoint',
    contactType: 'customer support',
    url: absoluteUrl('/contact'),
    availableLanguage: ['en'],
  },
};

export const WEBSITE_JSON_LD = {
  '@context': 'https://schema.org',
  '@type': 'WebSite',
  '@id': `${SITE_URL}/#website`,
  name: SITE_NAME,
  url: SITE_URL,
  description: SITE_DESCRIPTION,
  publisher: { '@id': `${SITE_URL}/#organization` },
  inLanguage: 'en',
};

export const SOFTWARE_APPLICATION_JSON_LD = {
  '@context': 'https://schema.org',
  '@type': 'WebApplication',
  '@id': `${SITE_URL}/#software`,
  name: SITE_NAME,
  url: SITE_URL,
  applicationCategory: 'BusinessApplication',
  operatingSystem: 'Web',
  browserRequirements: 'Requires a modern web browser with JavaScript for the Studio; public guides and sample pages are static HTML.',
  description:
    'Web application that composes source-traced baseline and change evidence from one boundary and one window, with a reviewer PDF, CSV, JSON, evidence manifest and an Evidence Room for versions, notes and reviewer links.',
  publisher: { '@id': `${SITE_URL}/#organization` },
  offers: {
    '@type': 'AggregateOffer',
    priceCurrency: 'USD',
    lowPrice: '500',
    highPrice: '15000',
    offerCount: '4',
  },
};

export const PLAN_OFFERS_JSON_LD = [
  {
    '@type': 'Offer',
    name: 'Baseline Pack',
    description: 'One boundary, one window, all five public sources, field-data enrichment, reviewer PDF/CSV/JSON/manifest, a human-checked final pack, one revision round and Evidence Room onboarding.',
    price: '2500',
    priceCurrency: 'USD',
    availability: 'https://schema.org/InStock',
    url: absoluteUrl('/pricing'),
    priceSpecification: {
      '@type': 'PriceSpecification',
      price: '2500',
      priceCurrency: 'USD',
      valueAddedTaxIncluded: false,
    },
  },
  {
    '@type': 'Offer',
    name: 'Evidence Room Starter',
    description: '10 active sites, 1 seat, monthly re-reads and change digest, reviewer links, versions and notes. $500 per month or $5,000 per year.',
    price: '500',
    priceCurrency: 'USD',
    availability: 'https://schema.org/InStock',
    url: absoluteUrl('/pricing'),
    priceSpecification: {
      '@type': 'UnitPriceSpecification',
      price: '500',
      priceCurrency: 'USD',
      billingDuration: 'P1M',
      unitCode: 'MON',
    },
  },
  {
    '@type': 'Offer',
    name: 'Evidence Room Starter annual',
    description: 'Evidence Room Starter billed annually: $5,000 per year (two months free).',
    price: '5000',
    priceCurrency: 'USD',
    availability: 'https://schema.org/InStock',
    url: absoluteUrl('/pricing'),
    priceSpecification: {
      '@type': 'UnitPriceSpecification',
      price: '5000',
      priceCurrency: 'USD',
      billingDuration: 'P1Y',
      unitCode: 'ANN',
    },
  },
  {
    '@type': 'Offer',
    name: 'Evidence Room Professional',
    description: '100 active sites, 5 seats, portfolio grouping, API access and partner evidence jobs. $1,500 per month or $15,000 per year.',
    price: '1500',
    priceCurrency: 'USD',
    availability: 'https://schema.org/InStock',
    url: absoluteUrl('/pricing'),
    priceSpecification: {
      '@type': 'UnitPriceSpecification',
      price: '1500',
      priceCurrency: 'USD',
      billingDuration: 'P1M',
      unitCode: 'MON',
    },
  },
  {
    '@type': 'Offer',
    name: 'Evidence Room Professional annual',
    description: 'Evidence Room Professional billed annually: $15,000 per year (two months free).',
    price: '15000',
    priceCurrency: 'USD',
    availability: 'https://schema.org/InStock',
    url: absoluteUrl('/pricing'),
    priceSpecification: {
      '@type': 'UnitPriceSpecification',
      price: '15000',
      priceCurrency: 'USD',
      billingDuration: 'P1Y',
      unitCode: 'ANN',
    },
  },
  {
    '@type': 'Offer',
    name: 'Evidence Room Enterprise',
    description: 'Unlimited sites and seats, API access, annual invoicing and custom terms. Price on request.',
    price: '0',
    priceCurrency: 'USD',
    availability: 'https://schema.org/InStock',
    url: absoluteUrl('/contact?plan=enterprise'),
    priceSpecification: {
      '@type': 'PriceSpecification',
      priceCurrency: 'USD',
      description: 'Custom pricing on request',
    },
  },
];

export const SERVICE_CATALOG_JSON_LD = {
  '@context': 'https://schema.org',
  '@type': 'Service',
  '@id': `${SITE_URL}/#service`,
  name: 'GeoContextualize baseline evidence',
  provider: { '@id': `${SITE_URL}/#organization` },
  serviceType: 'Baseline and change evidence for conservation and nature finance',
  areaServed: 'Global',
  description:
    'Source-traced baseline and change evidence from public Earth-observation data, delivered as a reviewed Baseline Pack and kept in an Evidence Room.',
  offers: { '@type': 'OfferCatalog', name: 'GeoContextualize plans', itemListElement: PLAN_OFFERS_JSON_LD },
};

export function faqJsonLd(faqs: Array<{ q: string; a: string }>) {
  return {
    '@context': 'https://schema.org',
    '@type': 'FAQPage',
    mainEntity: faqs.map((item) => ({
      '@type': 'Question',
      name: item.q,
      acceptedAnswer: { '@type': 'Answer', text: item.a },
    })),
  };
}

export function breadcrumbJsonLd(items: Array<{ name: string; path: string }>) {
  return {
    '@context': 'https://schema.org',
    '@type': 'BreadcrumbList',
    itemListElement: items.map((item, index) => ({
      '@type': 'ListItem',
      position: index + 1,
      name: item.name,
      item: absoluteUrl(item.path),
    })),
  };
}
