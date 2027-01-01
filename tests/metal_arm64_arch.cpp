// Standalone checks for the one-word IR and timing policy on both hosts.
#include <cassert>
#include <cstdint>
#include "../src/metal/arm64_ir.hpp"
#include "../src/metal/arm64_schedule.hpp"

int main() {
    for (unsigned dst = 0; dst < 32; ++dst) {
        for (unsigned chunk = 0; chunk < 4; ++chunk) {
            for (unsigned imm : {0u,1u,0x8000u,65535u}) {
                auto word = arm_const(true,dst,imm,chunk);
                assert(arm_is_ir(word));
                assert(arm_select(word) == ((chunk ? 0xf2800000u : 0xd2800000u) |
                       (chunk<<21) | (imm<<5) | dst));
            }
        }
        for (unsigned a = 0; a < 32; ++a) {
            assert(arm_select(arm_op(AI_MOVE,false,dst,a)) == (0x2a0003e0u | a<<16 | dst));
            for (unsigned b = 0; b < 32; ++b) {
                auto operands = b<<16 | a<<5 | dst;
                assert(arm_select(arm_op(AI_MUL,false,dst,a,b)) == (0x1b007c00u | operands));
                assert(arm_select(arm_op(AI_ADD,true,dst,a,b)) == (0x8b000000u | operands));
                assert(arm_select(arm_op(AI_SDIV,true,dst,a,b)) == (0x9ac00c00u | operands));
                assert(arm_select(arm_op(AI_MOD,false,dst,a,b)) == (0x1b008200u | b<<16 | a<<10 | dst));
            }
        }
    }
    for (unsigned i : {0u,1u,4095u}) {
        assert(arm_select(arm_access(false,2,true,8,19,i)) == (0x79c00268u | i<<10));
        assert(arm_select(arm_access(true,8,false,0,31,i)) == (0xf90003e0u | i<<10));
    }
    for (int i : {-262143,-1,0,1,262143})
        assert(arm_select(AI_JUMP | (i&0xffffffu)) == (0x14000000u | (i&0x3ffffffu)));
    for (unsigned w : {0xd65f03c0u,0xd503201fu,0x4e208400u,0x90000010u,0x14000000u})
        assert(!arm_is_ir(w) && arm_select(w) == w);

    using S = gpucc::ArmSchedule;
    S empty;
    empty.observe(S::mixed,3,0,0,0,8);
    empty.observe(S::front,10,8192,128,256,8);
    assert(!empty.rounds && empty.select() == S::mixed);
    empty.observe(S::mixed,15,8192,128,256,8);
    assert(empty.rounds == 1 && empty.candidates == 4);
    for (unsigned workers : {8u,32u}) {
        for (auto winner : {S::mixed,S::front,S::cpu,S::wide}) {
            S schedule;
            unsigned modes = workers == 8 ? 4 : 3;
            if (unsigned(winner) >= modes) continue;
            for (unsigned round = 0; round < 3*modes; ++round) {
                auto choice = schedule.select();
                assert(unsigned(choice) == round%modes);
                double time = choice == winner ? (round < modes ? 1000 : 10) : 20;
                schedule.observe(choice,time,16384,128,512,workers);
            }
            assert(schedule.select() == winner);
            schedule.observe(winner,20,1024,8,128,workers);
            assert(schedule.rounds <= 1 && schedule.candidates == 3);
        }
    }
}
