import axios from 'axios'
import { DuplicateSet, ExportData } from './types'

const API_BASE = 'http://127.0.0.1:5000/api'

export interface PaginatedResponse {
  duplicates: DuplicateSet[]
  pagination: {
    offset: number
    limit: number
    count: number
    total: number
    hasMore: boolean
  }
}

export async function loadDuplicatesFromServer(
  filterDeleted: boolean = false,
  offset: number = 0,
  limit: number = 100
): Promise<PaginatedResponse> {
  try {
    const response = await axios.get(`${API_BASE}/duplicates`, {
      params: {
        filter: filterDeleted ? 'true' : 'false',
        offset,
        limit
      }
    })
    return response.data
  } catch (error) {
    console.error('Error loading duplicates:', error)
    throw new Error('Failed to load duplicates from server')
  }
}

export async function loadMetadata(setIndex: number): Promise<{ original: any; duplicate: any }> {
  try {
    const response = await axios.get(`${API_BASE}/metadata/${setIndex}`)
    return response.data
  } catch (error) {
    console.error('Error loading metadata:', error)
    throw new Error('Failed to load metadata')
  }
}

export async function deleteFile(filepath: string): Promise<{ success: boolean; message: string }> {
  try {
    const response = await axios.post(`${API_BASE}/delete`, { path: filepath })
    return response.data
  } catch (error: any) {
    console.error('Error deleting file:', error)
    throw new Error(error.response?.data?.error || 'Failed to delete file')
  }
}

export async function bulkDeleteDuplicates(pairs: Array<{ original: string; duplicate: string }>): Promise<{
  success: boolean
  deleted: string[]
  deleted_count: number
  errors: string[]
  error_count: number
}> {
  try {
    const response = await axios.post(`${API_BASE}/bulk-delete-duplicates`, { pairs })
    return response.data
  } catch (error: any) {
    console.error('Error bulk deleting:', error)
    throw new Error(error.response?.data?.error || 'Failed to bulk delete')
  }
}

export async function checkFileExists(filepath: string): Promise<boolean> {
  try {
    const response = await axios.post(`${API_BASE}/file-exists`, { path: filepath })
    return response.data.exists
  } catch (error) {
    console.error('Error checking file:', error)
    return false
  }
}

export async function exportDecisions(data: ExportData): Promise<{ success: boolean; filename: string }> {
  try {
    const response = await axios.post(`${API_BASE}/export-decisions`, data)
    return response.data
  } catch (error) {
    console.error('Error exporting decisions:', error)
    throw new Error('Failed to export decisions')
  }
}

export function formatFileSize(mb?: number): string {
  if (!mb) return 'Unknown'
  return `${mb.toFixed(1)} MB`
}

export function formatResolution(pixels?: number, width?: number, height?: number): string {
  if (width && height) {
    const mp = ((width * height) / 1_000_000).toFixed(1)
    return `${width}×${height} (${mp} MP)`
  }
  if (!pixels) return 'Unknown'
  const mp = (pixels / 1_000_000).toFixed(1)
  return `${mp} MP`
}

export function formatPath(path: string): string {
  const parts = path.split('\\')
  if (parts.length > 3) {
    return `...\\${parts.slice(-3).join('\\')}`
  }
  return path
}
