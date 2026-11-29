import { HitlReviewWorkspace } from '@/components/mvp/HitlReviewWorkspace'

export default async function LectureReviewPage({
  params,
}: {
  params: Promise<{ id: string }>
}) {
  const { id } = await params
  return <HitlReviewWorkspace lectureId={decodeURIComponent(id)} />
}
