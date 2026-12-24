# Personal Profile

A publication-style personal research profile site (`jxtang.tech`) built with Next.js App Router static export and deployed on GitHub Pages.

## Structure

- `app/` — routes, layouts, SEO endpoints (`sitemap.ts`, `robots.ts`), and custom `not-found.tsx`.
- `components/` — shared UI, self-hosted KaTeX math blocks, Pagefind search, bilingual reader, and local AES-GCM protected reader.
- `content/profile.ts` — identity, publications, experience, links, and readings.
- `content/blog/posts/<slug>/` — one folder per blog post (`meta.ts` + `index.mdx` or standalone `public/blog/<slug>/index.html`).
- `content/notes/` — short technical notes (`notes.ts` + `<slug>/index.mdx`).
- `content/protected-posts.json` — public metadata for password-protected posts whose AES-GCM ciphertexts live under `public/protected/`.
- `content/entries.ts` — unified index feeding Home and `/archive`.
- `.generated/` — generated blog index, MDX map, and bilingual static HTML.
- `scripts/` — content generators, validator, RSS builder, encryption pipeline, and Buttondown email notifier.

## Local Development

```bash
npm install
npm run dev
```

To build and locally preview the static export (including Pagefind search):

```bash
npm run build
npm run preview
```

## Content Workflows

Create a new public blog post (allowed categories: `Technical explainers`, `Research systems`, `Build logs`, `Site notes`):

```bash
npm run blog:new -- --title "My New Post" --slug "my-new-post" --category "Technical explainers"
npm run content:generate
npm run content:validate
```

Create and encrypt a protected post (plaintext & passwords stay inside git-ignored `private/`):

```bash
npm run protected:new -- --slug my-private-note --title "My Private Note" --summary "Short public summary" --section notes
npm run protected:encrypt -- --slug my-private-note
```

Run checks and tests:

```bash
npm run typecheck
npm run content:validate
npm test
npm run build
```

## Deployment & Newsletter

Pushing to `main` triggers `.github/workflows/deploy.yml`, which runs `typecheck`, `test`, `build` (Next.js static export + unified Chinese/English Pagefind index + `public/rss.xml`), deploys `out/` to GitHub Pages, and idempotently notifies subscribers of newly published public posts via Buttondown.
