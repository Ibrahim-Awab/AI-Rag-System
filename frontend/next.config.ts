import type { NextConfig } from "next";

// All data comes from the FastAPI backend and is fetched in the browser, so
// Next's server-side data caching features (cacheComponents / partial
// prefetching) bring nothing here. They are left off to keep routing simple.
const nextConfig: NextConfig = {
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
