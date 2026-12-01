import type { NextConfig } from "next";

// All data comes from the FastAPI backend and is fetched in the browser, so
// Next's server-side data caching features (cacheComponents / partial
// prefetching) bring nothing here. They are left off to keep routing simple.
const nextConfig: NextConfig = {
  // Self-contained server bundle, only for the Docker image (frontend/Dockerfile sets
  // NEXT_OUTPUT=standalone). `next start` doesn't support standalone output, so local
  // `npm run build && npm run start` uses the normal output.
  output: process.env.NEXT_OUTPUT === "standalone" ? "standalone" : undefined,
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
