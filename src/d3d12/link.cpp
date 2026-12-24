#include "d3d12/link.h"

#include <string_view>
#include <vector>

namespace stratus::d3d12 {
namespace {

struct Member {
    std::string qualifiers;
    std::string type;
    std::string name;
    std::string array;
    std::string semantic;
};

struct Block {
    size_t begin = std::string::npos;
    size_t end = 0;
    std::vector<Member> members;
};

Member parse(std::string_view line) {
    Member member;
    const size_t colon = line.find(" : ");
    const size_t stop = line.rfind(';');
    if (colon == std::string_view::npos || stop == std::string_view::npos) return member;
    member.semantic = line.substr(colon + 3, stop - colon - 3);
    std::string_view declaration = line.substr(0, colon);
    declaration.remove_prefix(declaration.find_first_not_of(' '));
    const size_t nameAt = declaration.rfind(' ');
    std::string_view name = declaration.substr(nameAt + 1);
    const size_t bracket = name.find('[');
    if (bracket != std::string_view::npos) {
        member.array = name.substr(bracket);
        name = name.substr(0, bracket);
    }
    member.name = name;
    std::string_view type = declaration.substr(0, nameAt);
    const size_t typeAt = type.rfind(' ');
    if (typeAt != std::string_view::npos) {
        member.qualifiers = type.substr(0, typeAt + 1);
        type.remove_prefix(typeAt + 1);
    }
    member.type = type;
    return member;
}

Block find(const std::string& source, std::string_view name) {
    Block block;
    const std::string opening = "struct " + std::string(name) + "\n{\n";
    const size_t start = source.find(opening);
    if (start == std::string::npos) return block;
    size_t at = start + opening.size();
    block.begin = at;
    while (at < source.size() && source.compare(at, 2, "};") != 0) {
        const size_t next = source.find('\n', at);
        if (next == std::string::npos) return {};
        block.members.push_back(parse(std::string_view(source).substr(at, next - at)));
        at = next + 1;
    }
    block.end = at;
    return block;
}

void append(std::string& out, const std::string& qualifiers, const Member& slot,
            const std::string& name) {
    out += "    " + qualifiers + slot.type + " " + name + slot.array + " : " + slot.semantic +
           ";\n";
}

} // namespace

std::string linkStages(const std::string& vertexSource, const std::string& fragmentSource) {
    const Block outputs = find(vertexSource, "SPIRV_Cross_Output");
    const Block inputs = find(fragmentSource, "SPIRV_Cross_Input");
    if (outputs.begin == std::string::npos || inputs.begin == std::string::npos)
        return fragmentSource;

    std::vector<bool> placed(inputs.members.size());
    std::string members;
    size_t unused = 0;
    for (const Member& output : outputs.members) {
        const Member* input = nullptr;
        for (size_t i = 0; i < inputs.members.size(); ++i) {
            if (inputs.members[i].semantic != output.semantic) continue;
            input = &inputs.members[i];
            placed[i] = true;
        }
        if (input)
            append(members, input->qualifiers, output, input->name);
        else
            append(members, output.qualifiers, output, "stratus_unused" + std::to_string(unused++));
    }
    for (size_t i = 0; i < inputs.members.size(); ++i)
        if (!placed[i])
            append(members, inputs.members[i].qualifiers, inputs.members[i],
                   inputs.members[i].name);

    std::string result = fragmentSource;
    result.replace(inputs.begin, inputs.end - inputs.begin, members);
    return result;
}

} // namespace stratus::d3d12
