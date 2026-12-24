import type { Metadata } from "next";
import { Lock } from "lucide-react";
import { SmartLink } from "@/components/smart-link";
import { entries } from "@/content/entries";
import { formatDate, formatEntryType, groupEntriesByMonth } from "@/lib/content";

export const metadata: Metadata = {
  title: "Archive",
  description: "Chronological archive of writing, notes, projects, and readings.",
  alternates: {
    canonical: "/archive/"
  }
};

export default function ArchivePage() {
  const groups = groupEntriesByMonth(entries);

  return (
    <div className="archive-page">
      <header className="simple-page-header">
        <p className="eyebrow">Archive</p>
        <h1>Chronological index</h1>
        <p>All writing, notes, and projects grouped by publication month.</p>
      </header>
      {groups.map((group) => (
        <section className="archive-group" key={group.label}>
          <h2>{group.label}</h2>
          {group.entries.map((entry) => (
            <article className="archive-entry" id={entry.slug} key={entry.slug}>
              <div className="entry-title-line">
                <h3>
                  {entry.href ? (
                    <SmartLink
                      href={entry.href}
                      isStaticHtml={entry.isStaticHtml}
                      prefetch={false}
                    >
                      {entry.title}
                    </SmartLink>
                  ) : (
                    entry.title
                  )}
                </h3>
                {entry.isProtected ? (
                  <span className="blog-badge" aria-label="Protected">
                    <Lock aria-hidden="true" size={11} strokeWidth={2.2} />
                    Protected
                  </span>
                ) : null}
              </div>
              <p>{entry.summary}</p>
              <div className="entry-meta">
                <time dateTime={entry.date}>{formatDate(entry.date)}</time>
                <span aria-hidden="true">·</span>
                <span>{formatEntryType(entry.type)}</span>
              </div>
            </article>
          ))}
        </section>
      ))}
    </div>
  );
}
