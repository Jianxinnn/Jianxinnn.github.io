import type { Metadata } from "next";
import { AboutView } from "@/components/about-view";
import { profile } from "@/content/profile";

export const metadata: Metadata = {
  title: "About",
  description: profile.bio[0],
  alternates: {
    canonical: "/about/"
  }
};

export default function AboutPage() {
  return <AboutView />;
}
