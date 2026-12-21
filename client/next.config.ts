import type { NextConfig } from "next";

const backendProxyTarget = process.env.BACKEND_PROXY_TARGET ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  output: "standalone",
  // The image optimizer was the reachable surface in the Next advisory set
  // (attacker-supplied SVG/AVIF through /_next/image). This app does not use
  // next/image, so turn the optimizer off rather than carrying the parser.
  images: { unoptimized: true },
  async headers() {
    const base = [
      { key: "X-Content-Type-Options", value: "nosniff" },
      { key: "X-Frame-Options", value: "DENY" },
      { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
      { key: "Permissions-Policy", value: "geolocation=(self), camera=(), microphone=()" },
    ];
    return [
      { source: "/:path*", headers: base },
      { source: "/app", headers: [{ key: "X-Robots-Tag", value: "noindex, nofollow" }] },
      { source: "/app/:path*", headers: [{ key: "X-Robots-Tag", value: "noindex, nofollow" }] },
      { source: "/workspace", headers: [{ key: "X-Robots-Tag", value: "noindex, nofollow" }] },
      { source: "/workspace/:path*", headers: [{ key: "X-Robots-Tag", value: "noindex, nofollow" }] },
      { source: "/d/:path*", headers: [{ key: "X-Robots-Tag", value: "noindex, nofollow" }] },
    ];
  },
  async redirects() {
    return [
      {
        source: "/:path*",
        has: [{ type: "host", value: "www.geocontextualize.tech" }],
        destination: "https://geocontextualize.tech/:path*",
        permanent: true,
      },
    ];
  },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${backendProxyTarget}/:path*`,
      },
    ];
  },
};

export default nextConfig;
