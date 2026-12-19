import type { Metadata } from "next";
import { ConsentGate } from "@/components/ConsentGate";
import { Toaster } from "@/components/Toaster";
import "./globals.css";

/* Fonts are self-hosted so the page does not depend on a third-party font CDN. */

export const metadata: Metadata = {
  title: {
    default: 'GeoContextualize — reviewer-ready baseline evidence',
    template: '%s · GeoContextualize',
  },
  description:
    'Turn one boundary and one window into a source-traced baseline and change pack — and keep it answerable in an Evidence Room with versions, notes and change digests.',
  keywords:
    'baseline evidence, nature finance, MRV, verification, land cover change, NDVI, rainfall, field data, evidence manifest, conservation, TNFD, ESIA',
  icons: {
    icon: '/icon8.png',
  },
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
          href="/fonts/inter-var-latin.woff2"
          as="font"
          type="font/woff2"
          crossOrigin="anonymous"
        />
        <link
          rel="preload"
          href="/fonts/instrument-serif-latin.woff2"
          as="font"
          type="font/woff2"
          crossOrigin="anonymous"
        />
        <link
          rel="preload"
          href="/fonts/jetbrains-mono-var-latin.woff2"
          as="font"
          type="font/woff2"
          crossOrigin="anonymous"
        />
      </head>
      <body className="antialiased">
        {children}
        <Toaster />
        <ConsentGate />
      </body>
    </html>
  );
}
