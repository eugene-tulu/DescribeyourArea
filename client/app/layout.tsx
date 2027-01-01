import type { Metadata } from "next";
import { ConsentGate } from "@/components/ConsentGate";
import { JsonLd } from "@/components/JsonLd";
import { Toaster } from "@/components/Toaster";
import {
  ORGANIZATION_JSON_LD,
  SITE_DESCRIPTION,
  SITE_NAME,
  SITE_URL,
  SOFTWARE_APPLICATION_JSON_LD,
  WEBSITE_JSON_LD,
} from "@/lib/seo";
import "./globals.css";

/* Fonts are self-hosted so the page does not depend on a third-party font CDN. */

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default: 'GeoContextualize — reviewer-ready baseline evidence',
    template: '%s · GeoContextualize',
  },
  description: SITE_DESCRIPTION,
  applicationName: SITE_NAME,
  keywords:
    'reviewer-ready baseline pack, nature finance, conservation baseline evidence, MRV, verification, land cover change, NDVI, CHIRPS v3.0, rainfall, field data, evidence manifest, Evidence Room, TNFD, ESIA',
  authors: [{ name: SITE_NAME, url: SITE_URL }],
  creator: SITE_NAME,
  publisher: SITE_NAME,
  icons: {
    icon: '/icon8.png',
  },
  openGraph: {
    type: 'website',
    siteName: SITE_NAME,
    locale: 'en_GB',
    url: SITE_URL,
    title: 'GeoContextualize — reviewer-ready baseline evidence',
    description: SITE_DESCRIPTION,
  },
  twitter: {
    card: 'summary_large_image',
    title: 'GeoContextualize — reviewer-ready baseline evidence',
    description: SITE_DESCRIPTION,
  },
  other: {
    'geo-position': 'global',
  },
  formatDetection: { telephone: false, address: false, email: false },
  category: 'business',
};


export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head>
        <link
          rel="preload"
          href="/fonts/ibm-plex-sans-var-latin.woff2"
          as="font"
          type="font/woff2"
          crossOrigin="anonymous"
        />
        <link
          rel="preload"
          href="/fonts/ibm-plex-serif-400-latin.woff2"
          as="font"
          type="font/woff2"
          crossOrigin="anonymous"
        />
        <link
          rel="preload"
          href="/fonts/ibm-plex-mono-400-latin.woff2"
          as="font"
          type="font/woff2"
          crossOrigin="anonymous"
        />
      </head>
      <body className="antialiased">
        <JsonLd data={[ORGANIZATION_JSON_LD, WEBSITE_JSON_LD, SOFTWARE_APPLICATION_JSON_LD]} id="site-jsonld" />
        {children}
        <Toaster />
        <ConsentGate />
      </body>
    </html>
  );
}
