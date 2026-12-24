import type { Metadata } from "next";
import { ReadingsView } from "@/components/page-views";
import { profile } from "@/content/profile";

export const metadata: Metadata = {
  title: "Readings",
  description: "Curated papers, notes, and reading records.",
  alternates: {
    canonical: "/readings/"
  }
};

export default function ReadingsPage() {
  return <ReadingsView readings={profile.readings} />;
}
