use std::sync::{Arc, RwLock};

use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    ClientCapabilities, CreateTerminalRequest, CreateTerminalResponse, KillTerminalRequest,
    KillTerminalResponse, ReadTextFileRequest, ReadTextFileResponse, ReleaseTerminalRequest,
    ReleaseTerminalResponse, RequestPermissionRequest, RequestPermissionResponse, SessionId,
    SessionNotification, SessionUpdate, TerminalOutputRequest, TerminalOutputResponse,
    WaitForTerminalExitRequest, WaitForTerminalExitResponse, WriteTextFileRequest,
    WriteTextFileResponse,
};
use agent_client_protocol::{Client, Error};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

/// Bridge between the orchestrator/tools and the ACP client (Zed or an in-memory test harness).
#[async_trait]
pub trait AcpClientBridge: Send + Sync {
    fn client_capabilities(&self) -> ClientCapabilities;

    async fn send_update(
        &self,
        session_id: &SessionId,
        update: SessionUpdate,
    ) -> Result<(), Error>;

    async fn request_permission(
        &self,
        request: RequestPermissionRequest,
        cancel: &CancellationToken,
    ) -> Result<RequestPermissionResponse, Error>;

    async fn read_text_file(
        &self,
        request: ReadTextFileRequest,
        cancel: &CancellationToken,
    ) -> Result<ReadTextFileResponse, Error>;

    async fn write_text_file(
        &self,
        request: WriteTextFileRequest,
        cancel: &CancellationToken,
    ) -> Result<WriteTextFileResponse, Error>;

    async fn create_terminal(
        &self,
        request: CreateTerminalRequest,
        cancel: &CancellationToken,
    ) -> Result<CreateTerminalResponse, Error>;

    async fn terminal_output(
        &self,
        request: TerminalOutputRequest,
        cancel: &CancellationToken,
    ) -> Result<TerminalOutputResponse, Error>;

    async fn wait_for_terminal_exit(
        &self,
        request: WaitForTerminalExitRequest,
        cancel: &CancellationToken,
    ) -> Result<WaitForTerminalExitResponse, Error>;

    async fn kill_terminal(
        &self,
        request: KillTerminalRequest,
    ) -> Result<KillTerminalResponse, Error>;

    async fn release_terminal(
        &self,
        request: ReleaseTerminalRequest,
    ) -> Result<ReleaseTerminalResponse, Error>;
}

/// Live ACP bridge backed by `agent_client_protocol::v1::ConnectionTo<Client>`.
#[derive(Clone)]
pub struct LiveAcpBridge {
    connection: ConnectionTo<Client>,
    capabilities: Arc<RwLock<ClientCapabilities>>,
}

impl LiveAcpBridge {
    pub fn new(
        connection: ConnectionTo<Client>,
        capabilities: Arc<RwLock<ClientCapabilities>>,
    ) -> Self {
        Self {
            connection,
            capabilities,
        }
    }

    async fn send_cancellable<Req>(
        &self,
        request: Req,
        cancel: &CancellationToken,
    ) -> Result<Req::Response, Error>
    where
        Req: agent_client_protocol::JsonRpcRequest,
    {
        if cancel.is_cancelled() {
            return Err(Error::request_cancelled());
        }
        let sent = self.connection.send_request(request);
        let cancel_handle = sent.cancellation_handle();
        let fut = sent.block_task();
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = cancel_handle.cancel();
                Err(Error::request_cancelled())
            }
            res = fut => res,
        }
    }
}

#[async_trait]
impl AcpClientBridge for LiveAcpBridge {
    fn client_capabilities(&self) -> ClientCapabilities {
        self.capabilities
            .read()
            .map(|c| c.clone())
            .unwrap_or_default()
    }

    async fn send_update(
        &self,
        session_id: &SessionId,
        update: SessionUpdate,
    ) -> Result<(), Error> {
        self.connection
            .send_notification(SessionNotification::new(session_id.clone(), update))
    }

    async fn request_permission(
        &self,
        request: RequestPermissionRequest,
        cancel: &CancellationToken,
    ) -> Result<RequestPermissionResponse, Error> {
        self.send_cancellable(request, cancel).await
    }

    async fn read_text_file(
        &self,
        request: ReadTextFileRequest,
        cancel: &CancellationToken,
    ) -> Result<ReadTextFileResponse, Error> {
        self.send_cancellable(request, cancel).await
    }

    async fn write_text_file(
        &self,
        request: WriteTextFileRequest,
        cancel: &CancellationToken,
    ) -> Result<WriteTextFileResponse, Error> {
        self.send_cancellable(request, cancel).await
    }

    async fn create_terminal(
        &self,
        request: CreateTerminalRequest,
        cancel: &CancellationToken,
    ) -> Result<CreateTerminalResponse, Error> {
        self.send_cancellable(request, cancel).await
    }

    async fn terminal_output(
        &self,
        request: TerminalOutputRequest,
        cancel: &CancellationToken,
    ) -> Result<TerminalOutputResponse, Error> {
        self.send_cancellable(request, cancel).await
    }

    async fn wait_for_terminal_exit(
        &self,
        request: WaitForTerminalExitRequest,
        cancel: &CancellationToken,
    ) -> Result<WaitForTerminalExitResponse, Error> {
        self.send_cancellable(request, cancel).await
    }

    async fn kill_terminal(
        &self,
        request: KillTerminalRequest,
    ) -> Result<KillTerminalResponse, Error> {
        self.connection
            .send_request(request)
            .block_task()
            .await
    }

    async fn release_terminal(
        &self,
        request: ReleaseTerminalRequest,
    ) -> Result<ReleaseTerminalResponse, Error> {
        self.connection
            .send_request(request)
            .block_task()
            .await
    }
}
