#include "tokenizer.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
int main() {
    ink::Tokenizer tok;
    tok.load_tekken("/home/cb/models/Mistral-5-Flash-422B-A24B-Unbound/tekken.json");
    tok.set_chat_template(ink::Tokenizer::ChatTemplate::Mistral5);
    std::string req_s = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"describe\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}}]}]}";
    auto req = json::parse(req_s);
    std::vector<int> counts = {6};
    std::vector<std::pair<int,int>> grids = {{2,3}};
    auto ids = tok.encode_chat(req, &counts, &grids);
    int n10=0,n12=0,n13=0;
    for (int id : ids) { if (id==10) n10++; else if (id==12) n12++; else if (id==13) n13++; }
    printf("ids=%zu img=%d brk=%d end=%d\n", ids.size(), n10, n12, n13);
    std::string dec = tok.decode(ids, false);
    printf("decoded=[%s]\n", dec.c_str());
    return (n10==6 && n12==2 && n13==1) ? 0 : 1;
}
