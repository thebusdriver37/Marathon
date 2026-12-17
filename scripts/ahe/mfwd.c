/* Forward 127.0.0.1:<port> to a bind-mounted Unix socket inside a task container.
 * The deployed frontend is compiled loopback-only and the host firewall drops
 * container traffic, so no network path to the host is involved. Built static:
 * task images share nothing with it. */
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

static int pump(int from, int to) {
    char buffer[65536];
    ssize_t count = read(from, buffer, sizeof buffer);
    if (count <= 0) return -1;
    for (ssize_t sent = 0; sent < count;) {
        ssize_t wrote = write(to, buffer + sent, count - sent);
        if (wrote < 0) { if (errno == EINTR) continue; return -1; }
        sent += wrote;
    }
    return 0;
}

static void relay(int client, const struct sockaddr_un *target) {
    int upstream = socket(AF_UNIX, SOCK_STREAM, 0), one = 1;
    if (upstream < 0 || connect(upstream, (const struct sockaddr *)target, sizeof *target) < 0) _exit(1);
    setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    struct pollfd ends[2] = {{client, POLLIN, 0}, {upstream, POLLIN, 0}};
    for (;;) {
        if (poll(ends, 2, -1) < 0) { if (errno == EINTR) continue; _exit(1); }
        if (ends[0].revents && pump(client, upstream) < 0) _exit(0);
        if (ends[1].revents && pump(upstream, client) < 0) _exit(0);
    }
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: mfwd <port> <unix-socket>\n"); return 2; }
    signal(SIGCHLD, SIG_IGN);
    signal(SIGPIPE, SIG_IGN);
    struct sockaddr_in local = {.sin_family = AF_INET, .sin_port = htons(atoi(argv[1])),
                                .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    struct sockaddr_un target = {.sun_family = AF_UNIX};
    if (strlen(argv[2]) >= sizeof target.sun_path) return 2;
    strcpy(target.sun_path, argv[2]);
    int listener = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(listener, (struct sockaddr *)&local, sizeof local) < 0 || listen(listener, 64) < 0) {
        perror("mfwd");
        return 1;
    }
    for (;;) {
        int client = accept(listener, NULL, NULL);
        if (client < 0) continue;
        if (fork() == 0) { close(listener); relay(client, &target); }
        close(client);
    }
}
