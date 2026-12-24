#include "d3d12/lower.h"

#define SPV_ENABLE_UTILITY_CODE
#include <spirv.hpp>

#include <initializer_list>
#include <unordered_map>
#include <unordered_set>

namespace stratus::d3d12 {
namespace {

constexpr size_t kHeaderWords = 5;
constexpr size_t kBoundWord = 3;

struct Type {
    spv::Op op = spv::OpNop;
    uint32_t element = 0;
    uint32_t count = 0;
    uint32_t storage = 0;
    std::vector<uint32_t> members;
};

struct Module {
    std::unordered_map<uint32_t, Type> types;
    std::unordered_map<uint32_t, uint32_t> constants;
    std::unordered_map<uint32_t, uint32_t> valueTypes;
    std::unordered_map<uint32_t, std::vector<uint32_t>> chains;
    uint32_t boolType = 0;
};

struct VectorStore {
    uint32_t vectorType = 0;
    uint32_t storage = 0;
    uint32_t index = 0;
    std::vector<uint32_t> chain;
};

void emit(std::vector<uint32_t>& out, spv::Op op, std::initializer_list<uint32_t> operands) {
    out.push_back(static_cast<uint32_t>(operands.size() + 1) << spv::WordCountShift | op);
    out.insert(out.end(), operands);
}

void read(Module& module, const uint32_t* words, spv::Op op, uint32_t count) {
    switch (op) {
        case spv::OpTypeBool: module.boolType = words[1]; break;
        case spv::OpTypeVector:
        case spv::OpTypeMatrix:
            module.types[words[1]] = {op, words[2], words[3], 0, {}};
            break;
        case spv::OpTypeArray:
        case spv::OpTypeRuntimeArray: module.types[words[1]] = {op, words[2], 0, 0, {}}; break;
        case spv::OpTypeStruct:
            module.types[words[1]] = {op, 0, 0, 0, {words + 2, words + count}};
            break;
        case spv::OpTypePointer: module.types[words[1]] = {op, words[3], 0, words[2], {}}; break;
        case spv::OpConstant:
            module.constants[words[2]] = words[3];
            module.valueTypes[words[2]] = words[1];
            break;
        default: {
            bool hasResult = false;
            bool hasType = false;
            spv::HasResultAndType(op, &hasResult, &hasType);
            if (hasResult && hasType) module.valueTypes[words[2]] = words[1];
            if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain) && count > 4)
                module.chains[words[2]] = {words + 3, words + count};
            break;
        }
    }
}

bool findVectorStore(Module& module, uint32_t pointer, VectorStore& store) {
    const auto chain = module.chains.find(pointer);
    if (chain == module.chains.end()) return false;
    const std::vector<uint32_t>& ids = chain->second;
    if (module.constants.contains(ids.back())) return false;

    const Type& base = module.types[module.valueTypes[ids.front()]];
    if (base.op != spv::OpTypePointer) return false;
    uint32_t type = base.element;
    for (size_t i = 1; i + 1 < ids.size(); ++i) {
        const Type& current = module.types[type];
        if (current.op != spv::OpTypeStruct) {
            type = current.element;
            continue;
        }
        const uint32_t member = module.constants[ids[i]];
        if (member >= current.members.size()) return false;
        type = current.members[member];
    }
    if (module.types[type].op != spv::OpTypeVector) return false;
    store = {type, base.storage, ids.back(), {ids.begin(), ids.end() - 1}};
    return true;
}

} // namespace

void lowerDynamicVectorStores(std::vector<uint32_t>& words) {
    if (words.size() < kHeaderWords) return;
    Module module;
    size_t firstFunction = 0;
    bool needed = false;
    VectorStore store;
    for (size_t at = kHeaderWords; at < words.size();) {
        const auto op = static_cast<spv::Op>(words[at] & spv::OpCodeMask);
        const uint32_t count = words[at] >> spv::WordCountShift;
        if (count == 0 || at + count > words.size()) return;
        if (op == spv::OpFunction && !firstFunction) firstFunction = at;
        if (op == spv::OpStore)
            needed |= findVectorStore(module, words[at + 1], store);
        else
            read(module, words.data() + at, op, count);
        at += count;
    }
    if (!needed || !firstFunction) return;

    uint32_t bound = words[kBoundWord];
    std::vector<uint32_t> declarations;
    std::vector<uint32_t> body;
    std::unordered_map<uint64_t, uint32_t> pointers;
    std::unordered_map<uint64_t, uint32_t> indices;
    if (!module.boolType) {
        module.boolType = bound++;
        emit(declarations, spv::OpTypeBool, {module.boolType});
    }
    for (const auto& [id, type] : module.types)
        if (type.op == spv::OpTypePointer)
            pointers[uint64_t{type.storage} << 32 | type.element] = id;

    for (size_t at = firstFunction; at < words.size();) {
        const auto op = static_cast<spv::Op>(words[at] & spv::OpCodeMask);
        const uint32_t count = words[at] >> spv::WordCountShift;
        if (op != spv::OpStore || !findVectorStore(module, words[at + 1], store)) {
            body.insert(body.end(), words.begin() + at, words.begin() + at + count);
            at += count;
            continue;
        }
        const uint32_t value = words[at + 2];
        const Type& vector = module.types[store.vectorType];

        uint32_t target = store.chain.front();
        if (store.chain.size() > 1) {
            uint32_t& pointer = pointers[uint64_t{store.storage} << 32 | store.vectorType];
            if (!pointer) {
                pointer = bound++;
                emit(declarations, spv::OpTypePointer, {pointer, store.storage, store.vectorType});
            }
            target = bound++;
            body.push_back(static_cast<uint32_t>(store.chain.size() + 3) << spv::WordCountShift |
                           spv::OpAccessChain);
            body.push_back(pointer);
            body.push_back(target);
            body.insert(body.end(), store.chain.begin(), store.chain.end());
        }

        const uint32_t old = bound++;
        emit(body, spv::OpLoad, {store.vectorType, old, target});
        std::vector<uint32_t> parts;
        const uint32_t indexType = module.valueTypes[store.index];
        for (uint32_t component = 0; component < vector.count; ++component) {
            uint32_t& constant = indices[uint64_t{indexType} << 32 | component];
            if (!constant) {
                constant = bound++;
                emit(declarations, spv::OpConstant, {indexType, constant, component});
            }
            const uint32_t kept = bound++;
            const uint32_t chosen = bound++;
            const uint32_t part = bound++;
            emit(body, spv::OpCompositeExtract, {vector.element, kept, old, component});
            emit(body, spv::OpIEqual, {module.boolType, chosen, store.index, constant});
            emit(body, spv::OpSelect, {vector.element, part, chosen, value, kept});
            parts.push_back(part);
        }
        const uint32_t result = bound++;
        body.push_back(static_cast<uint32_t>(parts.size() + 3) << spv::WordCountShift |
                       spv::OpCompositeConstruct);
        body.push_back(store.vectorType);
        body.push_back(result);
        body.insert(body.end(), parts.begin(), parts.end());
        emit(body, spv::OpStore, {target, result});
        at += count;
    }

    std::vector<uint32_t> output(words.begin(), words.begin() + firstFunction);
    output.insert(output.end(), declarations.begin(), declarations.end());
    output.insert(output.end(), body.begin(), body.end());
    output[kBoundWord] = bound;
    words = std::move(output);
}

} // namespace stratus::d3d12
