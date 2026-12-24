import type { MetadataRoute } from "next";
import { profile } from "@/content/profile";

export const dynamic = "force-static";

export default function robots(): MetadataRoute.Robots {
  const siteUrl = profile.newsletter.siteUrl.replace(/\/+$/, "");

  return {
    rules: [
      {
        userAgent: "*",
        allow: "/",
        disallow: ["/protected/"]
      }
    ],
    sitemap: `${siteUrl}/sitemap.xml`
  };
}
