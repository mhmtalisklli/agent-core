import Darwin
import Dispatch
import Foundation
import LocalAuthentication

let context = LAContext()
let policy = LAPolicy.deviceOwnerAuthentication
context.touchIDAuthenticationAllowableReuseDuration = 0

var error: NSError?
guard context.canEvaluatePolicy(policy, error: &error) else {
    exit(EXIT_FAILURE)
}

context.evaluatePolicy(
    policy,
    localizedReason: "Confirm the local AgentCore operator for the one-time TASK-019 review"
) { verified, _ in
    exit(verified ? EXIT_SUCCESS : EXIT_FAILURE)
}

dispatchMain()
