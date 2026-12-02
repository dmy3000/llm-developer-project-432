"""Передача идентификаторов запроса через заголовки Temporal."""
from structlog.contextvars import bound_contextvars, get_contextvars
from temporalio import activity, client, worker
from temporalio.converter import PayloadConverter

from app.core.logging import get_logger

FIELDS = {"request_id": "card-request-id", "job_id": "card-job-id"}
log = get_logger(__name__)


class TraceClient(client.Interceptor):
    def intercept_client(self, next: client.OutboundInterceptor) -> client.OutboundInterceptor:
        return _TraceStart(next)


class _TraceStart(client.OutboundInterceptor):
    async def start_workflow(self, input: client.StartWorkflowInput):
        context = get_contextvars()
        input.headers = {
            **input.headers,
            **{header: PayloadConverter.default.to_payload(context[key])
               for key, header in FIELDS.items() if key in context},
        }
        return await super().start_workflow(input)


class TraceWorker(worker.Interceptor):
    def intercept_activity(self, next: worker.ActivityInboundInterceptor) -> worker.ActivityInboundInterceptor:
        return _TraceActivity(next)

    def workflow_interceptor_class(self, input: worker.WorkflowInterceptorClassInput):
        return _TraceWorkflow


class _TraceWorkflow(worker.WorkflowInboundInterceptor):
    def init(self, outbound: worker.WorkflowOutboundInterceptor) -> None:
        self.outbound = _TraceSchedule(outbound)
        super().init(self.outbound)

    async def execute_workflow(self, input: worker.ExecuteWorkflowInput):
        self.outbound.headers = {key: value for key, value in input.headers.items() if key in FIELDS.values()}
        return await super().execute_workflow(input)


class _TraceSchedule(worker.WorkflowOutboundInterceptor):
    def start_activity(self, input: worker.StartActivityInput):
        if self.headers:
            input.headers = {**input.headers, **self.headers}
        return super().start_activity(input)


class _TraceActivity(worker.ActivityInboundInterceptor):
    async def execute_activity(self, input: worker.ExecuteActivityInput):
        info = activity.info()
        context = {"workflow_id": info.workflow_id}
        for key, header in FIELDS.items():
            value = input.headers.get(header)
            if value is not None:
                try:
                    decoded = PayloadConverter.default.from_payload(value)
                except (ValueError, KeyError, RuntimeError):
                    continue
                if isinstance(decoded, str):
                    context[key] = decoded
        with bound_contextvars(**context):
            log.info("temporal_activity_started", activity=info.activity_type, attempt=info.attempt)
            try:
                result = await super().execute_activity(input)
            except Exception as error:
                log.warning("temporal_activity_failed", activity=info.activity_type, error_type=type(error).__name__)
                raise
            log.info("temporal_activity_finished", activity=info.activity_type)
            return result
