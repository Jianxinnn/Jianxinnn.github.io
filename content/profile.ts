export type Reading = {
  year: string;
  type: string;
  venue: string;
  title: string;
  description: string;
  tags: string[];
  links: Array<{
    label: string;
    href: string;
  }>;
};

export type Publication = {
  id: string;
  authors: string;
  links: Array<{
    label: string;
    href: string;
  }>;
  title: string;
  venue: string;
  year: string;
};

export const profile = {
  name: "Jianxin Tang",
  nameZh: "唐建新",
  siteTitle: "Jianxin Tang",
  headerTagline: "AI for Science · Research Notebook",
  shortRole: "AI for Science / Protein Engineering",
  role: "Protein Engineering, De Novo Design & AI for Science",
  location: "Shanghai",
  intro:
    "Ph.D. candidate in Pharmacy at ECNU working on AI for Science, focusing on protein design and research agents. Notes, open-source tools, and work in progress live here.",
  email: "jxtang@stu.ecnu.edu.cn",
  newsletter: {
    buttondownUsername: "ecnu_enzyme",
    siteUrl: "https://jxtang.tech"
  },
  assets: {
    logo: "/assets/brand/brand-mark.svg",
    avatar: "/assets/brand/jianxin-tang.webp",
    homeSketchBase: "/assets/brand/home-sketch-base.webp",
    homeSketchEar: "/assets/brand/home-sketch-ear.webp",
    homeSketchPaw: "/assets/brand/home-sketch-paw.webp"
  },
  nav: [
    { label: "Home", href: "/" },
    { label: "Projects", href: "/projects" },
    { label: "Blog", href: "/blog" },
    { label: "Notes", href: "/notes" },
    { label: "Readings", href: "/readings" },
    { label: "About", href: "/about" }
  ],
  links: [
    { label: "GitHub", href: "https://github.com/Jianxinnn" },
    {
      label: "Google Scholar",
      href: "https://scholar.google.com/citations?user=UYHlxe0AAAAJ&hl=zh-CN"
    }
  ],
  bio: [
    "I am Jianxin Tang, currently pursuing a Ph.D. in Pharmacy at East China Normal University (ECNU). My research centers on AI for Science, combining computational methods with biochemical expertise. I am currently working on collaborative research in genome editing tool design, selective catalysis, and protein engineering agents.",
    "Feel free to reach out for discussion or collaboration."
  ],
  readings: [] as Reading[],
  publications: [
    {
      id: "pub-acr-2026",
      year: "2026",
      title:
        "Artificial intelligence in oncology drug discovery: from target identification to therapeutic molecule generation",
      authors: "J Tang, J Xu, W Zhang, D Gong, Q Huang, X Cheng, H Li",
      venue: "Advanced Cancer Research 1 (2), 1-42",
      links: [
        {
          label: "DOI",
          href: "https://doi.org/10.55092/acr20260005"
        }
      ]
    },
    {
      id: "pub-bib-2026",
      year: "2026",
      title:
        "Transformer-based multidimensional feature fusion for accurate prediction of lipid nanoparticles transfection efficiency",
      authors: "D Gong, X Xie, J Tang, S Li, H Li",
      venue: "Briefings in Bioinformatics 27 (2), bbag092",
      links: [
        {
          label: "DOI",
          href: "https://doi.org/10.1093/bib/bbag092"
        }
      ]
    },
    {
      id: "pub-apsb-2026",
      year: "2026",
      title:
        "Artificial intelligence in biologic drug discovery: A review of methodological evolution and therapeutic applications",
      authors: "J Tang, D Gong, H Li, S Li",
      venue: "Acta Pharmaceutica Sinica B",
      links: [
        {
          label: "DOI",
          href: "https://doi.org/10.1016/j.apsb.2026.01.039"
        }
      ]
    },
    {
      id: "pub-ssc-2025",
      year: "2025",
      title: "Method development for potential drug target identification and drug discovery",
      authors: "D Gong, J Tang, B Wang, S Xiang, Z Feng, S Li, H Li",
      venue: "Scientia Sinica Chimica 55 (8), 2223-2242",
      links: [
        {
          label: "DOI",
          href: "https://doi.org/10.1360/SSC-2025-0118"
        }
      ]
    },
    {
      id: "pub-evollama-2024",
      year: "2024",
      title:
        "EvoLlama: Enhancing LLMs' Understanding of Proteins via Multimodal Structure and Sequence Representations",
      authors: "N Liu, C Sun, T Ji, J Tian, J Tang, Y Wu, M Lan",
      venue: "arXiv preprint arXiv:2412.11618",
      links: [
        {
          label: "arXiv",
          href: "https://arxiv.org/abs/2412.11618"
        }
      ]
    }
  ] satisfies Publication[]
};

export type Profile = typeof profile;
