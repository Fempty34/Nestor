import { HitlReviewWorkspace } from '@/components/mvp/HitlReviewWorkspace'

function safeDecodeLectureId(rawId: string): string {
  try {
    return decodeURIComponent(rawId)
  } catch {
    return rawId
  }
}

export default async function LectureReviewPage({
  params,
}: {
  params: Promise<{ id: string }>
}) {
  const { id } = await params
  return <HitlReviewWorkspace lectureId={safeDecodeLectureId(id)} />
}
