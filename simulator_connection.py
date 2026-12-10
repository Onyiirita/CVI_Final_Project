import socketio


class SimulatorServer(socketio.Server):
    def _handle_event(self, eio_sid, namespace, id, data):
        namespace = namespace or "/"
        sid = self.manager.sid_from_eio_sid(eio_sid, namespace)

        # Connect the simulator when its driving data arrives
        if sid is None and namespace == "/" and data[0] == "telemetry":
            self._handle_connect(eio_sid, namespace, None)

        return super()._handle_event(eio_sid, namespace, id, data)
