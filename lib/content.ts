import type { Entry } from "@/content/entries";

function isDateOnly(value: string) {
  return /^\d{4}-\d{2}-\d{2}$/.test(value);
}

function toSafeDate(value: string) {
  return isDateOnly(value) ? new Date(`${value}T00:00:00Z`) : new Date(value);
}

function entrySortTime(entry: Entry) {
  return toSafeDate(entry.updated ?? entry.date).getTime();
}

export function sortEntries(items: Entry[]) {
  return [...items].sort((a, b) => {
    const timeDifference = entrySortTime(b) - entrySortTime(a);

    if (timeDifference !== 0) {
      return timeDifference;
    }

    return a.slug.localeCompare(b.slug);
  });
}

export function getDateYear(value: string) {
  return String(toSafeDate(value).getUTCFullYear());
}

export function getDateMonthKey(value: string) {
  const date = toSafeDate(value);
  const year = date.getUTCFullYear();
  const month = String(date.getUTCMonth() + 1).padStart(2, "0");
  return `${year}-${month}`;
}

export function formatDate(value: string) {
  return new Intl.DateTimeFormat("en", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC"
  }).format(toSafeDate(value));
}

export function formatEntryType(type: Entry["type"]) {
  const labels: Record<Entry["type"], string> = {
    project: "Project",
    note: "Note",
    writing: "Blog",
    reading: "Reading",
    talk: "Talk",
    publication: "Publication"
  };

  return labels[type];
}

export function monthLabel(value: string) {
  return new Intl.DateTimeFormat("en", {
    month: "long",
    year: "numeric",
    timeZone: "UTC"
  })
    .format(toSafeDate(value))
    .toUpperCase();
}

export function monthName(value: string) {
  return new Intl.DateTimeFormat("en", {
    month: "long",
    timeZone: "UTC"
  }).format(toSafeDate(value));
}

export function groupEntriesByMonth(items: Entry[]) {
  const sortedByPublishedDate = [...items].sort((a, b) => {
    const dateDiff = toSafeDate(b.date).getTime() - toSafeDate(a.date).getTime();

    if (dateDiff !== 0) {
      return dateDiff;
    }

    const updatedDiff = entrySortTime(b) - entrySortTime(a);

    if (updatedDiff !== 0) {
      return updatedDiff;
    }

    return a.slug.localeCompare(b.slug);
  });

  return sortedByPublishedDate.reduce<Array<{ label: string; entries: Entry[] }>>(
    (groups, entry) => {
      const label = monthLabel(entry.date);
      const group = groups.find((item) => item.label === label);

      if (group) {
        group.entries.push(entry);
      } else {
        groups.push({ label, entries: [entry] });
      }

      return groups;
    },
    []
  );
}
