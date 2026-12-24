import { HomeView } from "@/components/home-view";
import { entries } from "@/content/entries";
import { profile } from "@/content/profile";
import { sortEntries } from "@/lib/content";

export default function HomePage() {
  const allEntries = sortEntries(entries);
  const currentWork = allEntries
    .filter((entry) => !entry.isProtected && !entry.href?.startsWith("/protected/"))
    .slice(0, 3);
  const currentWorkSlugs = new Set(currentWork.map((entry) => entry.slug));
  const history = allEntries.filter((entry) => !currentWorkSlugs.has(entry.slug));
  const newsletterAction = `https://buttondown.com/api/emails/embed-subscribe/${profile.newsletter.buttondownUsername}`;
  const siteUrl = profile.newsletter.siteUrl.replace(/\/+$/, "");
  const personJsonLd = {
    "@context": "https://schema.org",
    "@type": "Person",
    name: profile.name,
    url: siteUrl,
    image: `${siteUrl}${profile.assets.avatar}`,
    description: profile.intro,
    sameAs: profile.links.map((link) => link.href)
  };

  return (
    <>
      <script
        dangerouslySetInnerHTML={{ __html: JSON.stringify(personJsonLd) }}
        type="application/ld+json"
      />
      <HomeView
        currentWork={currentWork}
        history={history}
        newsletterAction={newsletterAction}
      />
    </>
  );
}
