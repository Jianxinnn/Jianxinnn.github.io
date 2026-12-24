import type { Metadata } from "next";
import { ReadingIndex } from "@/components/reading-index";
import { profile } from "@/content/profile";

export const metadata: Metadata = {
  title: "Readings",
  description: "Curated papers, notes, and reading records.",
  alternates: {
    canonical: "/readings/"
  }
};

export default function ReadingsPage() {
  return (
    <div className="readings-page">
      <header className="simple-page-header compact-page-header">
        <p className="eyebrow">Readings</p>
        <h1>Reading index</h1>
      </header>
      <ReadingIndex readings={profile.readings} />
    </div>
  );
}
