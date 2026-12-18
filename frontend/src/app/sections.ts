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
  /** False while the section still lives in the Streamlit app (migration phase 2). */
  available: boolean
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
        available: true,
        usesLlm: false,
      },
      {
        path: '/corpus/analyse',
        title: 'Analyse corpus',
        description: 'Inventory, sizes, topics and near-duplicates across a collection.',
        icon: BarChart3,
        available: true,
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
        available: true,
        usesLlm: true,
      },
      {
        path: '/graphs',
        title: 'Explore graphs',
        description: 'Visualise the knowledge graph around a question.',
        icon: Network,
        available: true,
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
        description: 'Browse ontologies, ask them questions, run SPARQL queries, load seeds.',
        icon: Boxes,
        available: false,
        usesLlm: true,
      },
      {
        path: '/ontology/build',
        title: 'Build ontology',
        description: 'Build, merge, edit and reason over OWL ontologies from your documents.',
        icon: Workflow,
        available: false,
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
        description: 'Review and delete collections, documents, ontologies and seeds.',
        icon: Settings2,
        available: true,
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
