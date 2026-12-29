/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * @file test_feedforward.cpp
 * @brief Check joint torque feedforward without a display
 */

#include <mujoco/mujoco.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "mujoco_sim.h"

namespace {

using mujoco_sim::SimControl;

void Check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

void CheckRejected(mujoco_sim::Simulator &sim, const SimControl &command, const std::string &name) {
    bool rejected = false;
    try {
        sim.SetControl(command);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    Check(rejected, "accepted " + name);
}

// Run the commands before the first physics step and check that step's motor torque.
void CheckTorque(mujoco_sim::Simulator &sim, double expected, const std::string &name,
        const std::function<void()> &send, double servo_target = 0.2) {
    int steps = 0;
    sim.SetObserveCallback([&](const auto &, const mujoco_sim::ObserveFrame &frame) {
        if (steps++ > 0) return;
        const auto *model = static_cast<const mjModel *>(frame.model);
        const auto *data = static_cast<const mjData *>(frame.data);
        Check(std::abs(data->actuator_force[1] - expected) < 1e-12,
            name + ": torque " + std::to_string(data->actuator_force[1]));
        for (int i = 0; i < 6 * model->nbody; ++i)
            Check(data->xfrc_applied[i] == 0, name + ": torque bypassed the actuator");
        for (int i = 0; i < model->nv; ++i)
            Check(data->qfrc_applied[i] == 0, name + ": torque bypassed the actuator");
        Check(data->ctrl[0] == servo_target, name + ": position actuator target");
    });
    sim.Run([&](const auto &) -> std::optional<SimControl> {
        if (steps == 0) send();
        return std::nullopt;
    }, [&] { return steps < 1; }, 5.0);
    Check(steps == 1, name + ": simulation did not step");
}

// Callers written before target_torque was added initialize the first six fields by position.
void CheckFieldOrder() {
    const SimControl command{true, {0.1}, {0.2}, {0.3}, {0.4}, {0.5}};
    Check(command.aux_target_pos == std::vector<double>{0.5} && command.target_torque.empty(),
        "the sixth field of SimControl must stay aux_target_pos");
}

// Read the inputs of the body actuators in the first physics step.
void CheckInputs(const std::string &directory, const std::string &scene, const std::vector<double> &expected,
        bool with_velocity = true) {
    const int count = static_cast<int>(expected.size());
    mujoco_sim::Simulator sim(directory + "/auxiliary_actuators.yaml", "feedforward_test", count,
        directory + "/" + scene, std::vector<double>(count, 0.0), {}, {}, false);
    int steps = 0;
    sim.SetObserveCallback([&](const auto &, const mujoco_sim::ObserveFrame &frame) {
        if (steps++ > 0) return;
        const auto *data = static_cast<const mjData *>(frame.data);
        for (int i = 0; i < count; ++i)
            Check(std::abs(data->ctrl[i] - expected[i]) < 1e-12,
                scene + ": input " + std::to_string(i) + " is " + std::to_string(data->ctrl[i]));
    });
    SimControl command;
    command.enable = true;
    command.target_pos.assign(count, 0.1);
    if (with_velocity) command.target_vel.assign(count, 0.0);
    command.kp.assign(count, 10.0);
    command.kd.assign(count, 1.0);
    // A velocity that is left out must not fall back to the previous one.
    SimControl moving = command;
    moving.target_vel.assign(count, 5.0);
    sim.Run([&](const auto &) {
        if (!with_velocity) sim.SetControl(moving);
        return std::optional<SimControl>(command);
    }, [&] { return steps < 1; }, 5.0);
    Check(steps == 1, scene + ": simulation did not step");
}

// Attaching a tool may change the first body actuator, but not how the unchanged ones are driven.
void CheckToolExchange(const std::string &directory, const std::string &temp) {
    const auto edit = [&](const std::string &file, const std::string &first) {
        std::ifstream in(directory + "/" + file);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string motors[] = {R"(<motor name="joint_a" joint="joint_a"/>)",
            R"(<motor name="joint_b" joint="joint_b"/>)"};
        const std::string changed[] = {first, R"(<velocity name="joint_b" joint="joint_b" kv="1"/>)"};
        for (int i = 0; i < 2; ++i) {
            const size_t at = text.find(motors[i]);
            Check(at != std::string::npos, "unexpected test scene " + file);
            text.replace(at, motors[i].size(), changed[i]);
        }
        std::ofstream(temp + "/" + file) << text;
    };
    edit("auxiliary_actuators.xml", R"(<position name="joint_a" joint="joint_a" kp="40"/>)");
    edit("tool_bare.xml", R"(<motor name="joint_a" joint="joint_a" gear="2"/>)");
    std::filesystem::copy_file(directory + "/tool_world.xml", temp + "/tool_world.xml");

    mujoco_sim::AuxiliaryActuators fingers;
    fingers.names = {"finger_a", "finger_b"};
    fingers.kp = {2.0, 2.0};
    fingers.kd = {0.1, 0.1};
    mujoco_sim::Simulator sim(directory + "/auxiliary_actuators.yaml", "feedforward_test", 2,
        temp + "/tool_world.xml", {0.0, 0.0}, {}, {}, false, fingers);
    int bare = 0, equipped = 0;
    sim.SetObserveCallback([&](const auto &, const mujoco_sim::ObserveFrame &frame) {
        const auto *data = static_cast<const mjData *>(frame.data);
        const bool attached = static_cast<const mjModel *>(frame.model)->nu > 2;
        ++(attached ? equipped : bare);
        Check(std::abs(data->ctrl[1] - 0.1) < 1e-12, std::string("input with the tool ") +
            (attached ? "attached" : "detached") + " is " + std::to_string(data->ctrl[1]));
    });
    SimControl command;
    command.enable = true;
    command.target_pos = {0.1, 0.1};
    command.kp = {10.0, 10.0};
    command.kd = {1.0, 1.0};
    int steps = 0;
    sim.Run([&](const auto &) {
        if (steps > 5) command.aux_target_pos = {0.0, 0.0};
        return std::optional<SimControl>(command);
    }, [&] { return ++steps <= 10; }, 5.0);
    Check(bare > 0 && equipped > 0, "the tool was not attached during the run");
}

// Commands may leave out the targets, also in a model whose first actuator is a motor.
void CheckOmittedTargets(const std::string &directory) {
    mujoco_sim::Simulator sim(directory + "/auxiliary_actuators.yaml", "feedforward_test", 8,
        directory + "/motor_first.xml", std::vector<double>(8, 0.0), {}, {}, false);
    std::vector<double> expected;
    int steps = 0;
    sim.SetObserveCallback([&](const auto &, const mujoco_sim::ObserveFrame &frame) {
        if (steps++ > 0) return;
        const auto *data = static_cast<const mjData *>(frame.data);
        for (int i = 0; i < 8; ++i)
            Check(std::abs(data->ctrl[i] - expected[i]) < 1e-12,
                "omitted targets: input " + std::to_string(i) + " is " + std::to_string(data->ctrl[i]));
    });
    const auto step = [&](const SimControl &command, const std::vector<double> &inputs) {
        expected = inputs;
        steps = 0;
        sim.Reset();
        sim.Run([&](const auto &) -> std::optional<SimControl> {
            if (steps > 0) return std::nullopt;
            SimControl previous;
            previous.enable = true;
            previous.target_pos.assign(8, 0.1);
            sim.SetControl(previous);
            return command;
        }, [&] { return steps < 1; }, 5.0);
        Check(steps == 1, "omitted targets: simulation did not step");
    };
    SimControl command;
    command.enable = true;
    step(command, {0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.0});
    command.target_torque = {0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    step(command, {0.5, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.0});
    command.target_pos = {0.2};
    command.kp.assign(8, 10.0);
    command.kd.assign(8, 0.0);
    step(command, {2.5, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 1.0});
}

}  // namespace

int main(int argc, char **argv) {
    try {
        CheckFieldOrder();
        Check(argc == 2, "expected test fixture directory");
        const std::string directory = argv[1];
        mujoco_sim::Simulator sim(directory + "/auxiliary_actuators.yaml", "feedforward_test", 4,
            directory + "/feedforward.xml", {0.0, 0.0, 0.0, 0.0}, {}, {}, false);

        SimControl command;
        command.enable = true;
        command.target_pos = {0.2, 0.1, 0.0, 0.0};
        command.target_vel = {0.0, 0.0, 0.0, 0.0};
        command.kp = {0.0, 10.0, 0.0, 0.0};
        command.kd = {0.0, 0.0, 0.0, 0.0};
        CheckTorque(sim, 1.0, "no feedforward", [&] { sim.SetControl(command); });

        SimControl with_torque = command;
        with_torque.target_torque = {0.0, 0.5, 0.0, 0.0};
        CheckTorque(sim, 1.5, "PD plus feedforward", [&] { sim.SetControl(with_torque); });
        CheckTorque(sim, 1.0, "feedforward removed", [&] {
            sim.SetControl(with_torque);
            sim.SetControl(command);
        });

        SimControl large = command;
        large.target_torque = {0.0, 10.0, 0.0, 0.0};
        CheckTorque(sim, 3.0, "actuator limit", [&] { sim.SetControl(large); });

        SimControl torque_only = with_torque;
        torque_only.kp.clear();
        torque_only.kd.clear();
        CheckTorque(sim, 0.5, "feedforward without gains", [&] { sim.SetControl(torque_only); });

        CheckTorque(sim, 0.0, "power off", [&] {
            sim.SetControl(with_torque);
            sim.SetControl(SimControl{});
        }, 0.0);
        // Power-off must take effect whatever the ignored torque contains.
        CheckTorque(sim, 0.0, "power off with an invalid torque", [&] {
            sim.SetControl(with_torque);
            SimControl off;
            off.target_torque = {std::numeric_limits<double>::quiet_NaN()};
            sim.SetControl(off);
        }, 0.0);
        CheckTorque(sim, 0.0, "reset", [&] {
            sim.SetControl(with_torque);
            sim.Reset();
        }, 0.0);

        CheckTorque(sim, 1.5, "rejected commands", [&] {
            sim.SetControl(with_torque);
            SimControl bad = with_torque;
            bad.target_pos = {0.0, 9.0, 0.0, 0.0};
            bad.target_torque = {1.0};
            CheckRejected(sim, bad, "a wrong torque count");
            bad.target_torque = {0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
            CheckRejected(sim, bad, "a non-finite torque");
            bad.target_torque = {0.0, 0.0, 1.0, 0.0};
            CheckRejected(sim, bad, "torque on a geared motor");
            bad.target_torque = {1.0, 0.0, 0.0, 0.0};
            CheckRejected(sim, bad, "torque on a position actuator");
            bad.target_torque = {0.0, 0.0, 0.0, 1.0};
            CheckRejected(sim, bad, "torque on a ball joint");
        });

        // Target 0.1 with kp 10: 0.1 is a target position, 1.0 is the output of the joint PD.
        CheckInputs(directory, "motor_first.xml", {1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 1.0});
        CheckInputs(directory, "servo_first.xml", {0.1, 1.0, 0.1});
        // A ball joint has no single axis for the joint PD and still follows the first actuator.
        CheckInputs(directory, "feedforward.xml", {0.1, 1.0, 1.0, 0.1});
        // A caller of a position-controlled robot may leave the target velocity out.
        CheckInputs(directory, "servo_first.xml", {0.1, 1.0, 0.1}, false);
        CheckOmittedTargets(directory);
        char temp[] = "/tmp/mujoco_tool_exchange_XXXXXX";
        Check(mkdtemp(temp) != nullptr, "cannot create a temporary directory");
        try {
            CheckToolExchange(directory, temp);
        } catch (...) {
            std::filesystem::remove_all(temp);
            throw;
        }
        std::filesystem::remove_all(temp);
        std::cout << "joint torque feedforward: PASS\n";
    } catch (const std::exception &error) {
        std::cerr << "joint torque feedforward: FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
