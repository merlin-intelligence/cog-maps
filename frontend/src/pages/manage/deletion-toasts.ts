import { toast } from 'sonner'

import { errorMessage } from '@/api/client'

/**
 * Runs a deletion for a ConfirmDialog: a toast on success (with the steps done, if any)
 * or on failure, which is rethrown so the dialog stays open.
 */
export async function runDeletion<T>(
  deletion: Promise<T>,
  success: (result: T) => { title: string; steps?: string[] },
): Promise<T> {
  try {
    const result = await deletion
    const { title, steps } = success(result)
    toast.success(title, steps?.length ? { description: steps.join(' ') } : undefined)
    return result
  } catch (error) {
    toast.error(errorMessage(error))
    throw error
  }
}
