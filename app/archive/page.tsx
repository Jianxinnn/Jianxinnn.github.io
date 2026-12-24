import type { Metadata } from "next";
import { ArchiveView } from "@/components/page-views";
import { entries } from "@/content/entries";
import { groupEntriesByMonth } from "@/lib/content";

export const metadata: Metadata = {
  title: "Archive",
  description: "Chronological archive of writing, notes, projects, and readings.",
  alternates: {
    canonical: "/archive/"
  }
};

export default function ArchivePage() {
  const groups = groupEntriesByMonth(entries);

  return <ArchiveView groups={groups} />;
}
