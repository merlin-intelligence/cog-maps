import {
  BarChart3,
  Boxes,
  FolderInput,
  type LucideIcon,
  MessagesSquare,
  Network,
  Settings2,
  Workflow,
} from 'lucide-react'

export type Section = {
  path: string
  title: string
  description: string
  icon: LucideIcon
  /** Whether it calls the language model: the header then shows which one, to change it. */
  usesLlm: boolean
}

export type SectionGroup = { label: string; sections: Section[] }

export const sectionGroups: SectionGroup[] = [
  {
    label: 'Corpus',
    sections: [
      {
        path: '/corpus/enrich',
        title: 'Enrich corpus',
        description:
          'Build your corpus from uploaded documents: PDF, Word, Excel, PowerPoint, CSV, text and Markdown.',
        icon: FolderInput,
        usesLlm: false,
      },
      {
        path: '/corpus/analyse',
        title: 'Analyse corpus',
        description: 'Inventory, sizes, topics and near-duplicates across a collection.',
        icon: BarChart3,
        usesLlm: false,
      },
    ],
  },
  {
    label: 'Knowledge',
    sections: [
      {
        path: '/ask',
        title: 'Ask',
        description: 'Ask questions over your corpus with hybrid graph and similarity retrieval.',
        icon: MessagesSquare,
        usesLlm: true,
      },
      {
        path: '/graphs',
        title: 'Explore graphs',
        description: 'Visualise the knowledge graph around a question.',
        icon: Network,
        usesLlm: false,
      },
    ],
  },
  {
    label: 'Ontology',
    sections: [
      {
        path: '/ontology/explore',
        title: 'Explore ontology',
        description: 'Browse ontologies, ask them questions and run SPARQL queries.',
        icon: Boxes,
        usesLlm: true,
      },
      {
        path: '/ontology/build',
        title: 'Build ontology',
        description: 'Build, merge, edit and reason over OWL ontologies from your documents.',
        icon: Workflow,
        usesLlm: true,
      },
    ],
  },
  {
    label: 'Administration',
    sections: [
      {
        path: '/manage',
        title: 'Manage',
        description: 'Review and delete collections, documents and ontologies; load and delete seeds.',
        icon: Settings2,
        usesLlm: false,
      },
    ],
  },
]

export const allSections = sectionGroups.flatMap((group) => group.sections)

/** The section a path belongs to (its own page or one below it), if any. */
export function sectionOf(pathname: string): Section | undefined {
  return allSections.find((s) => pathname === s.path || pathname.startsWith(`${s.path}/`))
}
