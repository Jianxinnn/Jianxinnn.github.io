import type { Metadata } from "next";
import { NotesView } from "@/components/page-views";
import { notes } from "@/content/notes/notes";
import { protectedNotes } from "@/content/protected-posts";
import { sortEntries } from "@/lib/content";

export const metadata: Metadata = {
  title: "Notes",
  description:
    "Short entries for formulas, small derivations, design observations, and research workflow fragments.",
  alternates: {
    canonical: "/notes/"
  }
};

export default function NotesPage() {
  const noteEntries = sortEntries([
    ...notes.map((note) => ({
      slug: note.slug,
      title: note.title,
      summary: note.summary,
      date: note.date,
      type: "note" as const,
      collaborators: note.tags?.join(" / ") ?? note.readingTime,
      image: note.image,
      href: `/notes/${note.slug}/`,
      updated: note.updated
    })),
    ...protectedNotes
      .filter((note) => note.listed !== false)
      .map((note) => ({
        slug: note.slug,
        title: note.title,
        summary: note.summary,
        date: note.date,
        type: "note" as const,
        collaborators: note.tags?.join(" / ") ?? note.readingTime,
        image: note.image,
        href: note.href,
        isProtected: true,
        updated: note.updated
      }))
  ]);

  return <NotesView entries={noteEntries} />;
}
