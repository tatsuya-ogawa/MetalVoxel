//
//  GameViewController.swift
//  MetalVoxel
//
//  Created by Tatsuya Ogawa on 2025/12/25.
//

import UIKit
import MetalKit

// Our iOS specific view controller
class GameViewController: UIViewController {

    var renderer: Renderer!
    var mtkView: MTKView!
    private var cloudToggleButton: UIButton?
    private var removeFragmentButton: UIButton?
    private let resolutionOptions: [UInt32] = [24, 32, 48, 64, 128, 256]

    override func viewDidLoad() {
        super.viewDidLoad()

        guard let mtkView = view as? MTKView else {
            print("View of Gameview controller is not an MTKView")
            return
        }
        self.mtkView = mtkView

        // Select the device to render with.  We choose the default device
        guard let defaultDevice = MTLCreateSystemDefaultDevice() else {
            print("Metal is not supported")
            return
        }
        
#if targetEnvironment(simulator)
        print("Metal 4 is not supported on simulator")
        return
#else
        // Check for Metal 4 support
        if !defaultDevice.supportsFamily(.metal4) {
            print("Metal 4 is not supported")
            return
        }
        
        mtkView.device = defaultDevice
        mtkView.backgroundColor = UIColor.black

        guard let newRenderer = Renderer(metalKitView: mtkView) else {
            print("Renderer cannot be initialized")
            return
        }

        renderer = newRenderer

        renderer.mtkView(mtkView, drawableSizeWillChange: mtkView.drawableSize)

        mtkView.delegate = renderer

        // Tap for editing/shooting
        let tap = UITapGestureRecognizer(target: self, action: #selector(handleTap(_:)))
        tap.numberOfTouchesRequired = 1
        mtkView.addGestureRecognizer(tap)
        
        // Pan for rotation (Orbit)
        let pan = UIPanGestureRecognizer(target: self, action: #selector(handlePan(_:)))
        mtkView.addGestureRecognizer(pan)
        
        // Pinch for zoom
        let pinch = UIPinchGestureRecognizer(target: self, action: #selector(handlePinch(_:)))
        mtkView.addGestureRecognizer(pinch)

        setupControls()
#endif
    }

    @objc private func handleTap(_ gesture: UITapGestureRecognizer) {
        guard let renderer = renderer, let mtkView = mtkView else { return }
        let point = gesture.location(in: mtkView)
        renderer.enqueueEdit(at: point, in: mtkView, type: .sphere)
    }
    
    @objc private func handlePan(_ gesture: UIPanGestureRecognizer) {
        guard let renderer = renderer else { return }
        
        let translation = gesture.translation(in: gesture.view)
        
        // sensitivity
        let scale: Float = 0.005
        
        renderer.cameraAzimuth -= Float(translation.x) * scale
        renderer.cameraElevation += Float(translation.y) * scale
        
        // Clamp elevation to avoid flipping
        let limit = Float.pi / 2.0 - 0.1
        renderer.cameraElevation = max(-limit, min(limit, renderer.cameraElevation))
        
        gesture.setTranslation(.zero, in: gesture.view)
    }
    
    @objc private func handlePinch(_ gesture: UIPinchGestureRecognizer) {
        guard let renderer = renderer else { return }
        
        // Inverse scale for natural feel (pinch in = zoom out, pinch out = zoom in)
        // Or standard: pinch out (scale > 1) -> zoom in (reduce distance)
        let scale = Float(gesture.scale)
        renderer.cameraDistance /= scale
        
        // Clamp distance
        renderer.cameraDistance = max(2.0, min(50.0, renderer.cameraDistance))
        
        gesture.scale = 1.0
    }

    private func setupControls() {
        let container = UIVisualEffectView(effect: UIBlurEffect(style: .systemThinMaterialDark))
        container.translatesAutoresizingMaskIntoConstraints = false
        container.layer.cornerRadius = 12
        container.clipsToBounds = true

        let resolutionLabel = UILabel()
        resolutionLabel.text = "Resolution"
        resolutionLabel.textColor = .white
        resolutionLabel.font = UIFont.systemFont(ofSize: 12, weight: .semibold)

        let resolutionTitles = resolutionOptions.map { "\($0)" }
        let resolutionControl = UISegmentedControl(items: resolutionTitles)
        if let index = resolutionOptions.firstIndex(of: 32) {
            resolutionControl.selectedSegmentIndex = index
        } else {
            resolutionControl.selectedSegmentIndex = 0
        }
        resolutionControl.addTarget(self, action: #selector(resolutionChanged(_:)), for: .valueChanged)

        let meshModeLabel = UILabel()
        meshModeLabel.text = "Mesh Mode"
        meshModeLabel.textColor = .white
        meshModeLabel.font = UIFont.systemFont(ofSize: 12, weight: .semibold)

        let meshModeControl = UISegmentedControl(items: ["Marching", "Dual"])
        meshModeControl.selectedSegmentIndex = renderer.meshExtractionMode == .dualContour ? 1 : 0
        meshModeControl.addTarget(self, action: #selector(meshModeChanged(_:)), for: .valueChanged)

        let modeLabel = UILabel()
        modeLabel.text = "Interaction Mode"
        modeLabel.textColor = .white
        modeLabel.font = UIFont.systemFont(ofSize: 12, weight: .semibold)
        
        let modeControl = UISegmentedControl(items: ["Direct", "Projectile"])
        modeControl.selectedSegmentIndex = 0
        modeControl.addTarget(self, action: #selector(modeChanged(_:)), for: .valueChanged)

        let cloudControl = UISegmentedControl(items: ["Clouds Off", "Clouds On"])
        cloudControl.selectedSegmentIndex = renderer.cloudsEnabled ? 1 : 0
        cloudControl.addTarget(self, action: #selector(cloudsChanged(_:)), for: .valueChanged)
        cloudToggleButton = nil
        
        // Auto CC Switch
        let autoCCLabel = UILabel()
        autoCCLabel.text = "Auto CC Mode"
        autoCCLabel.textColor = .white
        autoCCLabel.font = UIFont.systemFont(ofSize: 12, weight: .semibold)
        
        let autoCCSwitch = UISwitch()
        autoCCSwitch.isOn = renderer.isAutoCCEnabled
        autoCCSwitch.addTarget(self, action: #selector(autoCCToggled(_:)), for: .valueChanged)
        
        let autoCCStack = UIStackView(arrangedSubviews: [autoCCLabel, autoCCSwitch])
        autoCCStack.axis = .horizontal
        autoCCStack.spacing = 8
        autoCCStack.alignment = .center

        // Remove Fragment Button
        let btn = UIButton(type: .system)
        btn.setTitle("Remove Fragment", for: .normal)
        btn.backgroundColor = UIColor.systemRed.withAlphaComponent(0.8)
        btn.setTitleColor(.white, for: .normal)
        btn.setTitleColor(.gray, for: .disabled) // Visual feedback for disabled state
        btn.layer.cornerRadius = 8
        btn.addTarget(self, action: #selector(removeFragmentTapped(_:)), for: .touchUpInside)
        btn.isEnabled = !renderer.isAutoCCEnabled // Initial state based on auto CC
        removeFragmentButton = btn

        // Stack View Order: ... Cloud -> AutoCC -> RemoveFragment
        let stack = UIStackView(arrangedSubviews: [resolutionLabel, resolutionControl, meshModeLabel, meshModeControl, modeLabel, modeControl, cloudControl, autoCCStack, btn])
        stack.axis = .vertical
        stack.spacing = 8
        stack.translatesAutoresizingMaskIntoConstraints = false

        container.contentView.addSubview(stack)
        view.addSubview(container)

        NSLayoutConstraint.activate([
            container.leadingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.leadingAnchor, constant: 12),
            container.trailingAnchor.constraint(lessThanOrEqualTo: view.safeAreaLayoutGuide.trailingAnchor, constant: -12),
            container.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 12),

            stack.leadingAnchor.constraint(equalTo: container.contentView.leadingAnchor, constant: 12),
            stack.trailingAnchor.constraint(equalTo: container.contentView.trailingAnchor, constant: -12),
            stack.topAnchor.constraint(equalTo: container.contentView.topAnchor, constant: 12),
            stack.bottomAnchor.constraint(equalTo: container.contentView.bottomAnchor, constant: -12),
            
            btn.heightAnchor.constraint(equalToConstant: 40)
        ])
    }

    @objc private func resolutionChanged(_ sender: UISegmentedControl) {
        guard let renderer = renderer else { return }
        let index = max(0, min(sender.selectedSegmentIndex, resolutionOptions.count - 1))
        renderer.requestVoxelResolution(resolutionOptions[index])
    }

    @objc private func modeChanged(_ sender: UISegmentedControl) {
        guard let renderer = renderer else { return }
        renderer.interactionType = sender.selectedSegmentIndex == 0 ? .direct : .projectile
    }

    @objc private func meshModeChanged(_ sender: UISegmentedControl) {
        guard let renderer = renderer else { return }
        let mode: MeshExtractionMode = sender.selectedSegmentIndex == 0 ? .marchingCubes : .dualContour
        renderer.requestMeshExtractionMode(mode)
    }

    @objc private func cloudsChanged(_ sender: UISegmentedControl) {
        guard let renderer = renderer else { return }
        renderer.cloudsEnabled = sender.selectedSegmentIndex == 1
    }
    
    @objc private func removeFragmentTapped(_ sender: UIButton) {
        guard let renderer = renderer else { return }
        renderer.removeSmallestComponent()
    }
    
    @objc private func autoCCToggled(_ sender: UISwitch) {
        guard let renderer = renderer else { return }
        renderer.isAutoCCEnabled = sender.isOn
        removeFragmentButton?.isEnabled = !sender.isOn
        removeFragmentButton?.backgroundColor = sender.isOn ? UIColor.systemGray : UIColor.systemRed.withAlphaComponent(0.8)
    }
}
