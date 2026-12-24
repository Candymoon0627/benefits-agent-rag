export type Ref = { case_id: string; revision: number };
export type Task = Ref & { title: string; status: string };
export type Scope = { plans: string[]; conditions: string[] };
export type Source = { source_url: string; pdf_pages: number[]; text: string };
export type Hit = Source & { segment_id: string; chinese: string; english: string };
export type Turn = {
  role: "user" | "assistant";
  content: string;
  steps?: { tool: string; ok: boolean; denied: boolean; failed: boolean }[];
  pages?: (Source & { citation_id: string })[];
  traceId?: string;
  error?: boolean;
};
export type Workspace = {
  online: boolean;
  index?: string;
  error?: string;
  tasks: Task[];
  phoenix?: string;
  phoenix_error: boolean;
  event_error: boolean;
  budget?: { estimated_cny: number; limit_cny: number; unsettled: number; unavailable?: string };
};
export type Opened = { messages: Turn[]; readOnly: boolean; report: boolean; scope?: Scope };
export type Reply = { message: Turn; report?: Ref; task?: Ref; scope?: Scope };

export const taskUrl = (task: Ref) => `/api/tasks/${task.case_id}/${task.revision}`;
export const errorText = (e: unknown) =>
  e instanceof TypeError ? "连接中断，请确认本机服务和任务状态。" : (e as Error).message;

export async function request(path: string, data?: unknown) {
  const response = await fetch(path, data === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Benefits-UI": "1" },
    body: JSON.stringify(data),
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => null);
    throw new Error(typeof problem?.detail === "string" ? problem.detail :
      response.status === 422 ? "请检查输入内容及长度。" : "请求未完成，请检查本机服务和任务状态。");
  }
  return response;
}

export async function api<T>(path: string, data?: unknown): Promise<T> {
  return (await request(path, data)).json();
}
