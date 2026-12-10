package com.veyra.callbridge

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import androidx.compose.ui.platform.LocalContext
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import android.os.Handler
import android.os.Looper
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.veyra.callbridge.ui.theme.VEYRACallBridgeTheme
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

class MainActivity : ComponentActivity() {

    private var foreground by mutableStateOf(false)

    override fun onResume() {
        super.onResume()
        foreground = true
    }

    override fun onPause() {
        foreground = false
        super.onPause()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        setContent {
            VEYRACallBridgeTheme {
                CallBridgeScreen(foreground)
            }
        }
    }
}

private fun apiRequest(
    base: String,
    path: String,
    token: String,
    body: JSONObject? = null
): JSONObject {

    val connection = URL(
        base.trimEnd('/') + path
    ).openConnection() as HttpURLConnection

    try {
        connection.connectTimeout = 4000
        connection.readTimeout = 4000
        connection.instanceFollowRedirects = false

        connection.setRequestProperty(
            "Authorization", "Bearer $token"
        )

        if (body != null) {
            connection.requestMethod = "POST"
            connection.doOutput = true
            connection.setRequestProperty(
                "Content-Type", "application/json"
            )

            connection.outputStream.use {
                it.write(body.toString().toByteArray())
            }
        }

        val code = connection.responseCode

        if (code != 200) {
            throw IllegalStateException("HTTP $code")
        }

        return JSONObject(
            connection.inputStream.bufferedReader().use {
                it.readText()
            }
        )

    } finally {
        connection.disconnect()
    }
}

@Composable
fun CallBridgeScreen(foreground: Boolean) {

    var backend by remember {
        mutableStateOf("http://192.168.31.201:5012")
    }

    var token by remember { mutableStateOf("") }
    var phoneNumber by remember { mutableStateOf("") }

    var monitoring by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf(false) }

    var connectionStatus by remember {
        mutableStateOf("Not connected")
    }

    var csiStatus by remember { mutableStateOf("Unknown") }
    var bleStatus by remember { mutableStateOf("Unknown") }
    var trustedStatus by remember { mutableStateOf("Unknown") }
    var roomStatus by remember { mutableStateOf("Unknown") }
    var alertStatus by remember { mutableStateOf("Unknown") }


    val context = LocalContext.current

    var armed by remember { mutableStateOf(false) }
    var showArmConfirmation by remember { mutableStateOf(false) }
    var backendLive by remember { mutableStateOf(false) }
    var callCount by remember { mutableStateOf(0) }

    val validNumber = Regex("[+]91[6-9][0-9]{9}")
        .matches(phoneNumber.trim())

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (!granted) {
            armed = false
            connectionStatus = "Calling permission denied"
        }
    }

    LaunchedEffect(foreground, monitoring) {
        if (!foreground || !monitoring) {
            armed = false
        }
    }

    var receivedCount by remember { mutableStateOf(0) }

    val logs = remember { mutableStateListOf<String>() }
    val handler = remember { Handler(Looper.getMainLooper()) }

    DisposableEffect(monitoring, foreground, backend, token, armed, phoneNumber) {

        val active = java.util.concurrent.atomic.AtomicBoolean(true)

        val poller = object : Runnable {

            override fun run() {

                if (!active.get()) return

                if (busy) {
                    handler.postDelayed(this, 2000)
                    return
                }

                busy = true

                val address = backend.trim()
                val secret = token.trim()
                val allowCall = armed && validNumber &&
                    context.checkSelfPermission(
                        Manifest.permission.CALL_PHONE
                    ) == PackageManager.PERMISSION_GRANTED
                val contact = phoneNumber.trim()

                Thread {

                    try {

                        val result = apiRequest(
                            address,
                            "/api/bridge/status",
                            secret
                        )

                        if (!result.optBoolean("authenticated")) {
                            throw IllegalStateException(
                                "Authentication failed"
                            )
                        }

                        val request = result.optJSONObject(
                            "call_request"
                        )

                        var acknowledged = false
                        var requestId = ""
                        var claimed = false

                        if (
                            active.get() &&
                            request != null &&
                            request.optBoolean("dry_run", false)
                        ) {

                            requestId = request.getString("id")

                            val ack = JSONObject()
                                .put("id", requestId)
                                .put("status", "dry_run_received")

                            val response = apiRequest(
                                address,
                                "/api/bridge/ack",
                                secret,
                                ack
                            )

                            acknowledged = response.optBoolean("ok")
                        }


                        if (
                            active.get() &&
                            allowCall &&
                            request != null &&
                            request.opt("dry_run") == false &&
                            !request.optBoolean("manual_test", false) &&
                            result.optBoolean("automatic_calling") &&
                            result.optBoolean("alert") &&
                            result.optBoolean("csi_online") &&
                            result.optBoolean("ble_online") &&
                            !result.optBoolean("trusted", true)
                        ) {
                            requestId = request.getString("id")

                            val claim = JSONObject()
                                .put("id", requestId)
                                .put("status", "call_claimed")

                            claimed = apiRequest(
                                address,
                                "/api/bridge/ack",
                                secret,
                                claim
                            ).optBoolean("ok")
                        }

                        handler.post {

                            busy = false

                            if (active.get()) {

                                connectionStatus = "Connected"

                                backendLive = result.optBoolean(
                                    "automatic_calling"
                                )

                                if (
                                    claimed &&
                                    armed &&
                                    monitoring &&
                                    foreground &&
                                    phoneNumber.trim() == contact &&
                                    context.checkSelfPermission(
                                        Manifest.permission.CALL_PHONE
                                    ) == PackageManager.PERMISSION_GRANTED
                                ) {
                                    armed = false

                                    try {
                                        context.startActivity(
                                            Intent(
                                                Intent.ACTION_CALL,
                                                Uri.fromParts(
                                                    "tel", contact, null
                                                )
                                            )
                                        )

                                        callCount++

                                        logs.add(
                                            0,
                                            "Dialing initiated: " +
                                                requestId.take(12)
                                        )
                                    } catch (e: Exception) {
                                        logs.add(
                                            0,
                                            "Dialing failed: ${e.message}"
                                        )
                                    }
                                }



                                csiStatus =
                                    if (result.optBoolean("csi_online"))
                                        "Online" else "Offline"

                                bleStatus =
                                    if (result.optBoolean("ble_online"))
                                        "Online" else "Offline"

                                trustedStatus =
                                    if (result.optBoolean("trusted"))
                                        "Detected" else "Not detected"

                                roomStatus = result.optString(
                                    "room", "Unknown"
                                )

                                alertStatus =
                                    if (result.optBoolean("alert"))
                                        "Active" else "Inactive"

                                if (acknowledged) {

                                    receivedCount++

                                    logs.add(
                                        0,
                                        "Dry-run acknowledged: " +
                                            requestId.take(12)
                                    )

                                    if (logs.size > 20) {
                                        logs.removeAt(logs.lastIndex)
                                    }
                                }
                            }
                        }

                    } catch (e: Exception) {

                        handler.post {
                            busy = false

                            if (active.get()) {
                                connectionStatus =
                                    "Error: ${e.message}"
                            }
                        }
                    }

                }.start()

                handler.postDelayed(this, 2000)
            }
        }

        if (monitoring && foreground) {
            handler.post(poller)
        }

        onDispose {
            active.set(false)
            handler.removeCallbacks(poller)
        }
    }

    Scaffold { padding ->

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {

            Text(
                "VEYRA",
                style = MaterialTheme.typography.headlineLarge
            )

            Text("Verified Contact Call Bridge")

            HorizontalDivider()

            Text(
                if (armed) "AUTOMATIC CALLING ARMED"
                else "CALLING DISARMED",
                color = MaterialTheme.colorScheme.primary
            )

            Text(
                if (backendLive)
                    "Backend live calling enabled"
                else
                    "Backend in dry-run mode"
            )

            OutlinedTextField(
                value = backend,
                onValueChange = { backend = it },
                label = { Text("Backend address") },
                enabled = !monitoring,
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )

            OutlinedTextField(
                value = token,
                onValueChange = { token = it },
                label = { Text("Authentication token") },
                visualTransformation =
                    PasswordVisualTransformation(),
                enabled = !monitoring,
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )

            Button(
                onClick = {
                    monitoring = !monitoring

                    connectionStatus =
                        if (monitoring)
                            "Connecting..."
                        else
                            "Monitoring stopped"
                },
                enabled = token.isNotBlank() &&
                    backend.isNotBlank(),
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    if (monitoring)
                        "STOP MONITORING"
                    else
                        "START MONITORING"
                )
            }

            Text("Connection: $connectionStatus")

            HorizontalDivider()

            Text(
                "Live VEYRA status",
                style = MaterialTheme.typography.titleLarge
            )

            Text("CSI receiver: $csiStatus")
            Text("BLE scanner: $bleStatus")
            Text("Trusted device: $trustedStatus")
            Text("Room state: $roomStatus")
            Text("Alert: $alertStatus")

            HorizontalDivider()

            OutlinedTextField(
                value = phoneNumber,
                onValueChange = { phoneNumber = it },
                label = { Text("Verified contact") },
                enabled = !armed,
                placeholder = { Text("+91XXXXXXXXXX") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )


            Text(
                "Use a consenting personal contact. " +
                "Enter a full +91 mobile number."
            )

            Button(
                onClick = {
                    permissionLauncher.launch(
                        Manifest.permission.CALL_PHONE
                    )
                },
                enabled = !armed,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text("GRANT CALLING PERMISSION")
            }

            Button(
                onClick = {
                    if (armed) {
                        armed = false
                    } else {
                        showArmConfirmation = true
                    }
                },
                enabled = armed || (
                    monitoring &&
                    backendLive &&
                    validNumber &&
                    connectionStatus == "Connected" &&
                    alertStatus == "Inactive"
                ),
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    if (armed) "DISARM CALLING"
                    else "ARM AUTOMATIC CALLING"
                )
            }

            if (showArmConfirmation) {
                AlertDialog(
                    onDismissRequest = {
                        showArmConfirmation = false
                    },
                    title = {
                        Text("Arm automatic calling?")
                    },
                    text = {
                        Text(
                            "VEYRA may automatically call " +
                            phoneNumber.trim() +
                            " when unverified movement is detected. " +
                            "Keep the application open."
                        )
                    },
                    confirmButton = {
                        TextButton(
                            onClick = {
                                showArmConfirmation = false

                                if (
                                    validNumber &&
                                    monitoring &&
                                    foreground &&
                                    backendLive &&
                                    alertStatus == "Inactive" &&
                                    context.checkSelfPermission(
                                        Manifest.permission.CALL_PHONE
                                    ) == PackageManager.PERMISSION_GRANTED
                                ) {
                                    armed = true
                                } else {
                                    connectionStatus =
                                        "Cannot arm: check permission and status"
                                }
                            }
                        ) {
                            Text("ARM")
                        }
                    },
                    dismissButton = {
                        TextButton(
                            onClick = {
                                showArmConfirmation = false
                            }
                        ) {
                            Text("CANCEL")
                        }
                    }
                )
            }

            Text("Calls initiated: $callCount")


            HorizontalDivider()

            Text(
                "Request activity",
                style = MaterialTheme.typography.titleLarge
            )

            Text("Acknowledged requests: $receivedCount")

            if (logs.isEmpty()) {
                Text("No requests received.")
            }

            logs.forEach {
                Text(it)
            }

            HorizontalDivider()

            Text(
                "Keep this application open during monitoring."
            )

            Text(
                "Dry-run requests never initiate calls. " +
                "Calling disarms after a dialing attempt."
            )
        }
    }
}
